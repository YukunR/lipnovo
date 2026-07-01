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

    def forward(self, x, add_mask, rope=None, attn_bias=None):
        B, L, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.h, self.dh).transpose(1, 2)
        k = k.view(B, L, self.h, self.dh).transpose(1, 2)
        v = v.view(B, L, self.h, self.dh).transpose(1, 2)
        if rope is not None:
            cos, sin = rope
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        # add_mask: (B,1,1,L) additive pad mask. attn_bias: (B,h,L,L) per-head
        # mass-relationship bias (Lever B). Their sum keeps -inf at padded keys.
        mask = add_mask if attn_bias is None else add_mask + attn_bias
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).contiguous().view(B, L, -1)
        return self.o(out)


class DiagIonFingerprint(nn.Module):
    """D3: class-diagnostic-ion presence fingerprint, added (zero-init) to the
    precursor conditioning token so the decoder can read ion->class evidence.

    From the mined table (class -> polarity -> [{kind, value}]) we take the UNION
    of diagnostic features deduped by (kind, polarity, binned m/z). For a spectrum
    we set ``fp[f] = max intensity of any peak matching feature f within tol`` (0 if
    none), polarity-gated. A zero-init Linear maps the (F,) vector to ``d_model`` and
    the result is added to the precursor token => identical at warm-start, learned
    during retrain; gated by ``model.class_diag_feats``.

    Multi-hot over the ION DICTIONARY (not over classes) keeps it NON-circular: the
    model learns ion->class itself, rather than being conditioned on a predicted class.
    """

    POL = {"unknown": 0, "positive": 1, "negative": 2}

    def __init__(self, table: dict, d_model: int, tol_da: float = 0.02) -> None:
        super().__init__()
        feats = []                       # (is_nl, center_mz, polarity_id)
        seen = set()
        for cls, byp in (table or {}).items():
            for pol, ents in byp.items():
                pid = self.POL.get(pol, 0)
                for e in ents:
                    key = (e["kind"], pid, round(float(e["value"]), 2))
                    if key in seen:
                        continue
                    seen.add(key)
                    feats.append((1.0 if e["kind"] == "nl" else 0.0,
                                  float(e["value"]), pid))
        F = max(len(feats), 1)
        is_nl = torch.tensor([f[0] for f in feats] or [0.0])
        center = torch.tensor([f[1] for f in feats] or [0.0])
        polid = torch.tensor([f[2] for f in feats] or [0], dtype=torch.long)
        self.register_buffer("is_nl", is_nl)        # (F,)
        self.register_buffer("center", center)      # (F,)
        self.register_buffer("polid", polid)        # (F,)
        self.tol = tol_da
        self.n_feat = len(feats)
        self.proj = nn.Linear(F, d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, mz, intensity, peak_mask, precursor, polarity):
        # mz, intensity, peak_mask: (B,P); precursor, polarity: (B,)
        valid = (~peak_mask).to(mz.dtype)                          # (B,P)
        mzv = mz[:, :, None]                                       # (B,P,1)
        val = torch.where(self.is_nl[None, None, :].bool(),
                          precursor[:, None, None] - mzv, mzv)     # (B,P,F)
        match = (val - self.center[None, None, :]).abs() <= self.tol
        w = intensity[:, :, None] * valid[:, :, None] * match.to(mz.dtype)  # (B,P,F)
        fp = w.max(dim=1).values                                   # (B,F) strongest match
        pol_ok = (polarity[:, None] == self.polid[None, :]).to(mz.dtype)
        return self.proj(fp * pol_ok)                              # (B,d)


class PerPeakDiagIonFeatures(nn.Module):
    """v5 Stage-1: per-PEAK diagnostic-ion evidence attached to each peak token.

    Unlike :class:`DiagIonFingerprint` (one pooled vector on the precursor token,
    which was D3-inert), this attaches evidence to EACH peak so the encoder learns
    which peaks support which class. For peak ``p`` and diagnostic feature ``f`` we
    form two PEAK-LOCAL channels, preserving WHICH ion the peak matches:

      * ``match_f * rel_intensity``  — the peak's per-spectrum relative intensity if
        it matches feature ``f`` within ``tol_da`` (0 otherwise);
      * ``match_f * ppm_offset``     — the signed ppm offset to ``f``'s center,
        clipped to ``±ppm_clip`` and scaled to ~[-1,1] (0 when no match, so the
        match channel disambiguates "0 = no match" from "0 = exact match").

    NL features use ``precursor - mz``; ion features use ``mz``. Polarity-gated. A
    zero-init ``Linear(2F, d)`` maps the (B,P,2F) stack to (B,P,d) and is ADDED to
    the peak embedding => identical at warm-start, learned during retrain. Gated by
    ``model.perpeak_diag_feats``.
    """

    POL = {"unknown": 0, "positive": 1, "negative": 2}

    def __init__(self, table: dict, d_model: int, tol_da: float = 0.02,
                 ppm_clip: float = 50.0) -> None:
        super().__init__()
        feats = []                       # (is_nl, center_mz, polarity_id)
        seen = set()
        for cls, byp in (table or {}).items():
            for pol, ents in byp.items():
                pid = self.POL.get(pol, 0)
                for e in ents:
                    key = (e["kind"], pid, round(float(e["value"]), 2))
                    if key in seen:
                        continue
                    seen.add(key)
                    feats.append((1.0 if e["kind"] == "nl" else 0.0,
                                  float(e["value"]), pid))
        F = max(len(feats), 1)
        self.register_buffer("is_nl", torch.tensor([f[0] for f in feats] or [0.0]))
        self.register_buffer("center", torch.tensor([f[1] for f in feats] or [0.0]))
        self.register_buffer("polid", torch.tensor([f[2] for f in feats] or [0],
                                                    dtype=torch.long))
        self.tol = tol_da
        self.ppm_clip = ppm_clip
        self.n_feat = len(feats)
        self.proj = nn.Linear(2 * F, d_model)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, mz, intensity, peak_mask, precursor, polarity):
        # mz, intensity, peak_mask: (B,P); precursor, polarity: (B,)
        valid = (~peak_mask).to(mz.dtype)                              # (B,P)
        mx = (intensity * valid).amax(dim=1, keepdim=True).clamp_min(1e-9)
        rel = intensity / mx                                           # (B,P) per-spectrum
        mzv = mz[:, :, None]                                           # (B,P,1)
        val = torch.where(self.is_nl[None, None, :].bool(),
                          precursor[:, None, None] - mzv, mzv)         # (B,P,F)
        diff = val - self.center[None, None, :]                        # (B,P,F)
        match = diff.abs() <= self.tol
        pol_ok = (polarity[:, None] == self.polid[None, :])[:, None, :]  # (B,1,F)
        m = (match & pol_ok & valid.bool()[:, :, None]).to(mz.dtype)   # (B,P,F)
        ppm = (diff / self.center[None, None, :].clamp_min(1e-6)) * 1e6
        ppm = (ppm.clamp(-self.ppm_clip, self.ppm_clip) / self.ppm_clip)
        feat = torch.cat([m * rel[:, :, None], m * ppm], dim=-1)       # (B,P,2F)
        return self.proj(feat)                                         # (B,P,d)


class NLAttentionBias(nn.Module):
    """Per-head additive attention bias from pairwise m/z deltas.

    For tokens i,j the signed delta ``mz_i - mz_j`` is Fourier-encoded and
    projected to one scalar per head -> a ``(B, h, L, L)`` bias added to the
    attention logits. This lets peaks attend by MASS RELATIONSHIP (complementary
    ions, headgroup / neutral losses); the precursor conditioning token carries
    precursor m/z, so peak<->precursor deltas are covered by the same mechanism.
    Zero-init projection => the bias is 0 at warm-start (identical until learned).
    """

    def __init__(self, n_heads: int, min_wavelength: float,
                 max_wavelength: float, dim: int = 32) -> None:
        super().__init__()
        self.fourier = FourierMZ(dim, min_wavelength, max_wavelength)
        self.proj = nn.Linear(dim, n_heads)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, mz_full):                       # (B, L)
        delta = mz_full[:, :, None] - mz_full[:, None, :]   # (B, L, L)
        bias = self.proj(self.fourier(delta))               # (B, L, L, h)
        return bias.permute(0, 3, 1, 2)                      # (B, h, L, L)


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

    def forward(self, x, add_mask, rope=None, attn_bias=None):
        x = x + self.drop(self.attn(self.norm1(x), add_mask, rope, attn_bias))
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

        # Lever B: per-head NL/precursor attention bias (zero-init => off at
        # warm-start). Gated by model.nl_attn_bias; bias Fourier dim is small to
        # bound the (B,L,L,dim) intermediate.
        self.nl_attn_bias = cfg.get("nl_attn_bias", False)
        self.nl_bias = None
        if self.nl_attn_bias:
            self.nl_bias = NLAttentionBias(
                cfg["n_heads"], cfg["fourier_min_wavelength"],
                cfg["fourier_max_wavelength"], dim=cfg.get("nl_bias_dim", 32))

        # D3: class-diagnostic-ion fingerprint added (zero-init) to the precursor
        # conditioning token. Gated by model.class_diag_feats; needs the mined table
        # injected as model_cfg["_diag_table"] by build_model. Off => warm-start-identical.
        self.class_diag_feats = cfg.get("class_diag_feats", False)
        self.diag_fp = None
        if self.class_diag_feats and cfg.get("_diag_table"):
            self.diag_fp = DiagIonFingerprint(
                cfg["_diag_table"], d, tol_da=cfg.get("class_diag_tol_da", 0.02))

        # v5 Stage-1: per-PEAK diagnostic-ion features (zero-init => off at warm-start).
        # Gated by model.perpeak_diag_feats; needs the mined table in _diag_table.
        self.perpeak_diag_feats = cfg.get("perpeak_diag_feats", False)
        self.perpeak_diag = None
        if self.perpeak_diag_feats and cfg.get("_diag_table"):
            self.perpeak_diag = PerPeakDiagIonFeatures(
                cfg["_diag_table"], d, tol_da=cfg.get("class_diag_tol_da", 0.02),
                ppm_clip=cfg.get("perpeak_ppm_clip", 50.0))

        # v5 Stage-1: dedicated spectrum-GLOBAL co-occurrence token (a 4th cond
        # token), kept SEPARATE from the per-peak features. Content comes entirely
        # from the co-occurrence projection (real) OR a learned capacity token
        # (dummy control, to isolate co-occurrence info from added token capacity).
        # Mutually exclusive; either bumps N_COND 3->4 so all downstream indexing
        # (key_pad, RoPE/mz_bias, slot stride, head slices) tracks automatically.
        self.global_cooccur_token = cfg.get("global_cooccur_token", False)
        self.global_cooccur_dummy = cfg.get("global_cooccur_dummy", False)
        self.global_cooccur = None
        self.dummy_global = None
        if self.global_cooccur_token and cfg.get("_diag_table"):
            # DiagIonFingerprint pools the per-feature max-match relative intensity
            # into a (B,F) presence vector = which diagnostic ions co-occur.
            self.global_cooccur = DiagIonFingerprint(
                cfg["_diag_table"], d, tol_da=cfg.get("class_diag_tol_da", 0.02))
        elif self.global_cooccur_dummy:
            self.dummy_global = nn.Parameter(torch.zeros(d))
        # N_COND bumps 3->4 ONLY when a global token is actually added, so all
        # downstream indexing (key_pad, RoPE/mz_bias, slot stride, head slices) tracks.
        self.N_COND = 3 + (1 if (self.global_cooccur is not None
                                 or self.dummy_global is not None) else 0)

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

    def _embed_peaks(self, mz, intensity, precursor=None, peak_mask=None,
                     polarity=None):
        mz_feat = self.mz_proj(self.fourier(mz))
        it_feat = self.int_mlp(torch.stack([intensity, torch.sqrt(intensity.clamp_min(0))], -1))
        out = mz_feat + it_feat
        if self.nl_proj is not None and precursor is not None:
            # neutral loss = precursor - peak m/z (per peak)
            delta = precursor[:, None] - mz                 # (B, P)
            out = out + self.nl_proj(self.fourier(delta))
        if self.perpeak_diag is not None and precursor is not None \
                and peak_mask is not None and polarity is not None:
            out = out + self.perpeak_diag(mz, intensity, peak_mask, precursor, polarity)
        return out

    def _append_global(self, cond, mz, intensity, peak_mask, prec, polarity, B):
        """Append the v5 spectrum-global co-occurrence token (or dummy capacity
        token) as the last cond token, when enabled. No-op otherwise."""
        if self.global_cooccur is not None:
            g = self.global_cooccur(mz, intensity, peak_mask, prec, polarity)  # (B,d)
            return torch.cat([cond, g[:, None, :]], dim=1)
        if self.dummy_global is not None:
            return torch.cat([cond, self.dummy_global[None, None, :].expand(B, 1, -1)], dim=1)
        return cond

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
        peaks = self._embed_peaks(mz, intensity, prec, peak_mask=peak_mask,
                                  polarity=batch["polarity"])   # (B, P, d)
        cond = self._cond_tokens(batch)                      # (B, 3, d)
        if self.diag_fp is not None:                         # D3: add to precursor token
            fp = self.diag_fp(mz, intensity, peak_mask, prec, batch["polarity"])
            cond = torch.cat([cond[:, :1] + fp[:, None, :], cond[:, 1:]], dim=1)
        cond = self._append_global(cond, mz, intensity, peak_mask, prec,
                                   batch["polarity"], B)      # (B, N_COND, d)
        x = torch.cat([cond, peaks], dim=1)                  # (B, N_COND+P, d)

        cond_mask = torch.zeros(B, self.N_COND, dtype=torch.bool, device=mz.device)
        key_pad = torch.cat([cond_mask, peak_mask], dim=1)   # True = pad
        add_mask = _additive_mask(key_pad)

        rope = None
        if self.mz_encoding == "rope":
            mz_full = torch.cat([torch.zeros(B, self.N_COND, device=mz.device), mz], dim=1)
            rope = build_rope_cache(mz_full, self.d // self.layers[0].attn.h)

        attn_bias = None
        if self.nl_bias is not None:
            # cond tokens: precursor m/z at idx 0, 0 for ce/rt; then peak m/z.
            mz_bias = torch.cat([prec[:, None],
                                 torch.zeros(B, self.N_COND - 1, device=mz.device),
                                 mz], dim=1)                 # (B, N_COND+P)
            attn_bias = self.nl_bias(mz_bias)

        for layer in self.layers:
            x = layer(x, add_mask, rope, attn_bias)
        x = self.norm(x)
        return x, key_pad

    def _forward_slots(self, batch):
        """Phase B: concat per-slot [cond(N_COND) + slot-tagged peaks] into one memory
        so the slots co-attend. Layout per slot: N_COND cond tokens then P peaks.
        ``slot_present[B,S]`` marks real slots; absent slots are fully masked."""
        mz, intensity = batch["mz"], batch["intensity"]      # (B, S, P)
        peak_mask, present = batch["peak_mask"], batch["slot_present"]
        B, S, P = mz.shape
        blocks, pads, mzs, mz_bias_blocks = [], [], [], []
        for s in range(S):
            sub = {"precursor_mz": batch["precursor_mz"][:, s],
                   "adduct": batch["adduct"][:, s],
                   "adduct_in": batch.get("adduct_in", batch["adduct"])[:, s],
                   "polarity": batch["polarity"][:, s],
                   "ce": batch["ce"][:, s], "rt": batch["rt"][:, s]}
            cond = self._cond_tokens(sub)                                  # (B, N_COND, d)
            prec_s = torch.nan_to_num(batch["precursor_mz"][:, s], nan=0.0)
            if self.diag_fp is not None:                                   # D3
                fp = self.diag_fp(mz[:, s], intensity[:, s], peak_mask[:, s],
                                  prec_s, batch["polarity"][:, s])
                cond = torch.cat([cond[:, :1] + fp[:, None, :], cond[:, 1:]], dim=1)
            cond = self._append_global(cond, mz[:, s], intensity[:, s],
                                       peak_mask[:, s], prec_s,
                                       batch["polarity"][:, s], B)         # (B, N_COND, d)
            pk = self._embed_peaks(mz[:, s], intensity[:, s], prec_s,
                                   peak_mask=peak_mask[:, s],
                                   polarity=batch["polarity"][:, s]) + self.slot_emb[s]  # (B, P, d)
            blocks.append(torch.cat([cond, pk], dim=1))                    # (B, N_COND+P, d)
            absent = ~present[:, s][:, None]                               # (B,1)
            cond_pad = absent.expand(B, self.N_COND)
            pads.append(torch.cat([cond_pad, peak_mask[:, s]], dim=1))     # (B, N_COND+P)
            if self.mz_encoding == "rope":
                mzs.append(torch.cat([torch.zeros(B, self.N_COND, device=mz.device),
                                      mz[:, s]], dim=1))
            if self.nl_bias is not None:
                mz_bias_blocks.append(torch.cat([
                    prec_s[:, None], torch.zeros(B, self.N_COND - 1, device=mz.device),
                    mz[:, s]], dim=1))                                     # (B, N_COND+P)
        x = torch.cat(blocks, dim=1)                                       # (B, S*(N_COND+P), d)
        key_pad = torch.cat(pads, dim=1)
        add_mask = _additive_mask(key_pad)
        rope = build_rope_cache(torch.cat(mzs, dim=1), self.d // self.layers[0].attn.h) \
            if self.mz_encoding == "rope" else None
        attn_bias = self.nl_bias(torch.cat(mz_bias_blocks, dim=1)) \
            if self.nl_bias is not None else None
        for layer in self.layers:
            x = layer(x, add_mask, rope, attn_bias)
        x = self.norm(x)
        return x, key_pad
