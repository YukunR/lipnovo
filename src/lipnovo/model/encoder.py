"""Permutation-invariant spectrum encoder with metadata conditioning tokens."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mz_encoding import FourierMZ, build_rope_cache, apply_rope


def _additive_mask(key_pad: torch.Tensor) -> torch.Tensor:
    """(B, L) bool pad mask -> (B, 1, 1, L) additive float mask (-inf at pad)."""
    m = torch.zeros_like(key_pad, dtype=torch.float32)
    m = m.masked_fill(key_pad, float("-inf"))
    return m[:, None, None, :]


class MultiheadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.h = n_heads
        self.dh = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def forward(self, x, add_mask, rope=None):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.h, self.dh).transpose(1, 2)
        k = k.view(B, L, self.h, self.dh).transpose(1, 2)
        v = v.view(B, L, self.h, self.dh).transpose(1, 2)
        if rope is not None:
            cos, sin = rope
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=add_mask,
            dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.o(out)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_mult: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiheadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ffn_mult * d_model), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(ffn_mult * d_model, d_model))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, add_mask, rope=None):
        x = x + self.drop(self.attn(self.norm1(x), add_mask, rope))
        x = x + self.drop(self.ff(self.norm2(x)))
        return x


class SpectrumEncoder(nn.Module):
    """Embeds peaks + conditioning into an encoder memory.

    Conditioning is prepended as three never-padded tokens: a precursor token
    (precursor m/z + adduct + polarity), a collision-energy token, and a
    retention-time token (each metadata value with its own missing-value flag).
    RT gets its own token (rather than being summed with CE) so the model can
    attend to it independently — RT carries real composition signal (reversed-
    phase elution tracks equivalent carbon number).
    """

    N_COND = 3

    def __init__(self, cfg: dict, n_adducts: int, n_polarity: int) -> None:
        super().__init__()
        d = cfg["d_model"]
        self.d = d
        self.mz_encoding = cfg["mz_encoding"]
        self.fourier = FourierMZ(d, cfg["fourier_min_wavelength"], cfg["fourier_max_wavelength"])
        self.mz_proj = nn.Linear(d, d)
        self.int_mlp = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))

        # C1 (v3): per-peak neutral-loss-from-precursor feature. m/z deltas to the
        # precursor are diagnostic of headgroup losses / fatty-acyl identity. Fourier
        # of (precursor - peak m/z), projected and ADDED to the peak embedding.
        # Zero-init projection => identical to the legacy path at warm-start (the
        # signal is learned during retrain); gated by model.neutral_loss_feats.
        self.neutral_loss_feats = cfg.get("neutral_loss_feats", False)
        self.nl_proj = None
        if self.neutral_loss_feats:
            self.nl_proj = nn.Linear(d, d)
            nn.init.zeros_(self.nl_proj.weight)
            nn.init.zeros_(self.nl_proj.bias)

        # conditioning embeddings
        self.adduct_emb = nn.Embedding(n_adducts, d)
        self.polarity_emb = nn.Embedding(n_polarity, d)
        self.prec_proj = nn.Linear(d, d)
        self.ce_proj = nn.Linear(d, d)
        self.rt_proj = nn.Linear(d, d)
        self.ce_missing = nn.Parameter(torch.zeros(d))
        self.rt_missing = nn.Parameter(torch.zeros(d))
        self.prec_token = nn.Parameter(torch.zeros(d))
        self.ce_token = nn.Parameter(torch.zeros(d))
        self.rt_token = nn.Parameter(torch.zeros(d))
        # Phase B: per-slot embedding added to a slot's peaks so co-attending pos/neg
        # spectra are distinguishable. Zero-init => a single slot is identical to the
        # flat single-mode path (regression guard).
        self.n_slots = cfg.get("n_slots", 2)
        self.slot_emb = nn.Parameter(torch.zeros(self.n_slots, d))

        self.layers = nn.ModuleList([
            EncoderLayer(d, cfg["n_heads"], cfg["ffn_mult"], cfg["dropout"])
            for _ in range(cfg["enc_layers"])])
        self.norm = nn.LayerNorm(d)

    def _embed_peaks(self, mz, intensity, precursor=None):
        mz_feat = self.mz_proj(self.fourier(mz))
        it_feat = self.int_mlp(torch.stack([intensity, torch.sqrt(intensity.clamp_min(0))], -1))
        out = mz_feat + it_feat
        if self.nl_proj is not None and precursor is not None:
            # neutral loss = precursor - peak m/z (per peak)
            delta = precursor[:, None] - mz                 # (B, P)
            out = out + self.nl_proj(self.fourier(delta))
        return out

    def _cond_tokens(self, batch):
        prec = batch["precursor_mz"]
        prec = torch.nan_to_num(prec, nan=0.0)
        prec_emb = self.prec_proj(self.fourier(prec)) \
            + self.adduct_emb(batch.get("adduct_in", batch["adduct"])) \
            + self.polarity_emb(batch["polarity"]) \
            + self.prec_token
        ce = batch["ce"]; ce_missing = ~torch.isfinite(ce)
        ce_emb = self.ce_proj(self.fourier(torch.nan_to_num(ce, nan=0.0)))
        ce_emb = torch.where(ce_missing[:, None], self.ce_missing[None, :], ce_emb) \
            + self.ce_token
        rt = batch["rt"]; rt_missing = ~torch.isfinite(rt)
        rt_emb = self.rt_proj(self.fourier(torch.nan_to_num(rt, nan=0.0)))
        rt_emb = torch.where(rt_missing[:, None], self.rt_missing[None, :], rt_emb) \
            + self.rt_token
        return torch.stack([prec_emb, ce_emb, rt_emb], dim=1)  # (B, 3, d)

    def forward(self, batch):
        if batch["mz"].dim() == 3:
            return self._forward_slots(batch)
        mz, intensity, peak_mask = batch["mz"], batch["intensity"], batch["peak_mask"]
        B = mz.shape[0]
        prec = torch.nan_to_num(batch["precursor_mz"], nan=0.0)
        peaks = self._embed_peaks(mz, intensity, prec)       # (B, P, d)
        cond = self._cond_tokens(batch)                      # (B, 2, d)
        x = torch.cat([cond, peaks], dim=1)                  # (B, 2+P, d)

        cond_mask = torch.zeros(B, self.N_COND, dtype=torch.bool, device=mz.device)
        key_pad = torch.cat([cond_mask, peak_mask], dim=1)   # True = pad
        add_mask = _additive_mask(key_pad)

        rope = None
        if self.mz_encoding == "rope":
            mz_full = torch.cat([torch.zeros(B, self.N_COND, device=mz.device), mz], dim=1)
            rope = build_rope_cache(mz_full, self.d // self.layers[0].attn.h)

        for layer in self.layers:
            x = layer(x, add_mask, rope)
        x = self.norm(x)
        return x, key_pad

    def _forward_slots(self, batch):
        """Phase B: concat per-slot [cond(N_COND) + slot-tagged peaks] into one memory
        so the slots co-attend. Layout per slot: N_COND cond tokens then P peaks.
        ``slot_present[B,S]`` marks real slots; absent slots are fully masked."""
        mz, intensity = batch["mz"], batch["intensity"]      # (B, S, P)
        peak_mask, present = batch["peak_mask"], batch["slot_present"]
        B, S, P = mz.shape
        blocks, pads, mzs = [], [], []
        for s in range(S):
            sub = {"precursor_mz": batch["precursor_mz"][:, s],
                   "adduct": batch["adduct"][:, s],
                   "adduct_in": batch.get("adduct_in", batch["adduct"])[:, s],
                   "polarity": batch["polarity"][:, s],
                   "ce": batch["ce"][:, s], "rt": batch["rt"][:, s]}
            cond = self._cond_tokens(sub)                                  # (B, N_COND, d)
            prec_s = torch.nan_to_num(batch["precursor_mz"][:, s], nan=0.0)
            pk = self._embed_peaks(mz[:, s], intensity[:, s], prec_s) + self.slot_emb[s]  # (B, P, d)
            blocks.append(torch.cat([cond, pk], dim=1))                    # (B, N_COND+P, d)
            absent = ~present[:, s][:, None]                               # (B,1)
            cond_pad = absent.expand(B, self.N_COND)
            pads.append(torch.cat([cond_pad, peak_mask[:, s]], dim=1))     # (B, N_COND+P)
            if self.mz_encoding == "rope":
                mzs.append(torch.cat([torch.zeros(B, self.N_COND, device=mz.device),
                                      mz[:, s]], dim=1))
        x = torch.cat(blocks, dim=1)                                       # (B, S*(N_COND+P), d)
        key_pad = torch.cat(pads, dim=1)
        add_mask = _additive_mask(key_pad)
        rope = build_rope_cache(torch.cat(mzs, dim=1), self.d // self.layers[0].attn.h) \
            if self.mz_encoding == "rope" else None
        for layer in self.layers:
            x = layer(x, add_mask, rope)
        x = self.norm(x)
        return x, key_pad
