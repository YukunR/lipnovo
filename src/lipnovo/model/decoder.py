"""Autoregressive transformer decoder over lipid target tokens."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: int, dropout: float) -> None:
        super().__init__()
        self.h = n_heads
        self.dh = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.self_qkv = nn.Linear(d_model, 3 * d_model)
        self.self_o = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.q = nn.Linear(d_model, d_model)
        self.kv = nn.Linear(d_model, 2 * d_model)
        self.cross_o = nn.Linear(d_model, d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(ffn_mult * d_model, d_model))
        self.drop = nn.Dropout(dropout)
        self.dropout = dropout

    def _heads(self, t):
        B, L, _ = t.shape
        return t.view(B, L, self.h, self.dh).transpose(1, 2)

    def forward(self, x, mem, mem_add_mask):
        B, L, _ = x.shape
        # masked self-attention (causal)
        h = self.norm1(x)
        q, k, v = self.self_qkv(h).chunk(3, dim=-1)
        q, k, v = self._heads(q), self._heads(k), self._heads(v)
        sa = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
        sa = sa.transpose(1, 2).contiguous().view(B, L, -1)
        x = x + self.drop(self.self_o(sa))
        # cross-attention to encoder memory
        h = self.norm2(x)
        q = self._heads(self.q(h))
        k, v = self.kv(mem).chunk(2, dim=-1)
        k, v = self._heads(k), self._heads(v)
        ca = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mem_add_mask,
            dropout_p=self.dropout if self.training else 0.0)
        ca = ca.transpose(1, 2).contiguous().view(B, L, -1)
        x = x + self.drop(self.cross_o(ca))
        # feed-forward
        x = x + self.drop(self.ff(self.norm3(x)))
        return x


class TokenDecoder(nn.Module):
    def __init__(self, cfg: dict, vocab_size: int, pad_id: int) -> None:
        super().__init__()
        d = cfg["d_model"]
        self.tok_emb = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(cfg.get("max_pos", 64), d)
        self.layers = nn.ModuleList([
            DecoderLayer(d, cfg["n_heads"], cfg["ffn_mult"], cfg["dropout"])
            for _ in range(cfg["dec_layers"])])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab_size)
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, dec_in, mem, mem_add_mask):
        B, L = dec_in.shape
        pos = torch.arange(L, device=dec_in.device).clamp_max(self.pos_emb.num_embeddings - 1)
        x = self.tok_emb(dec_in) + self.pos_emb(pos)[None]
        x = self.drop(x)
        for layer in self.layers:
            x = layer(x, mem, mem_add_mask)
        return self.out(self.norm(x))
