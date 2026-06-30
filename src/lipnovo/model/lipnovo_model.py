"""Full LipNovo encoder-decoder model."""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import SpectrumEncoder, _additive_mask
from .decoder import TokenDecoder


class IonMatchFeatures(nn.Module):
    """v2: per-spectrum diagnostic-ion match vector (B,F) for the class head.

    Same matching as the D3 DiagIonFingerprint (union of mined diagnostic ions/NLs,
    deduped by (kind, polarity, binned m/z); polarity-gated; tolerance ``tol_da``) but
    returns the RAW match vector with NO projection — so CAR's 85.03 / PC's 184.07 reach
    the discriminative class head DIRECTLY. The mem[:,0]-only head (v1) misses 85.03
    (CAR margin ~0); this feeds the ion in explicitly. Deterministic (no learned params)
    => the class head learns ion->class, non-circular. Feature value = per-spectrum
    max-normalized (relative) intensity of the strongest matching peak (domain-robust,
    matching the Phase-1 presence test)."""

    POL = {"unknown": 0, "positive": 1, "negative": 2}

    def __init__(self, table: dict, tol_da: float = 0.02) -> None:
        super().__init__()
        feats, seen = [], set()
        for _cls, byp in (table or {}).items():
            for pol, ents in byp.items():
                pid = self.POL.get(pol, 0)
                for e in ents:
                    key = (e["kind"], pid, round(float(e["value"]), 2))
                    if key in seen:
                        continue
                    seen.add(key)
                    feats.append((1.0 if e["kind"] == "nl" else 0.0,
                                  float(e["value"]), pid))
        self.n_feat = len(feats)
        self.register_buffer("is_nl", torch.tensor([f[0] for f in feats] or [0.0]))
        self.register_buffer("center", torch.tensor([f[1] for f in feats] or [0.0]))
        self.register_buffer("polid", torch.tensor([f[2] for f in feats] or [0],
                                                    dtype=torch.long))
        self.tol = float(tol_da)

    def forward(self, mz, intensity, peak_mask, precursor, polarity):
        # mz, intensity, peak_mask: (B,P); precursor, polarity: (B,)
        valid = (~peak_mask).to(mz.dtype)                              # (B,P)
        mx = (intensity * valid).amax(dim=1, keepdim=True).clamp_min(1e-9)
        rel = intensity / mx                                          # per-spectrum relative
        mzv = mz[:, :, None]                                          # (B,P,1)
        val = torch.where(self.is_nl[None, None, :].bool(),
                          precursor[:, None, None] - mzv, mzv)        # (B,P,F)
        match = (val - self.center[None, None, :]).abs() <= self.tol
        w = rel[:, :, None] * valid[:, :, None] * match.to(mz.dtype)  # (B,P,F)
        fp = w.max(dim=1).values                                      # (B,F)
        pol_ok = (polarity[:, None] == self.polid[None, :]).to(mz.dtype)
        return fp * pol_ok                                            # (B,F)


class CarIonFeatures(nn.Module):
    """2b: extra CAR-specific channels for the class head, ADDED alongside the v2 ion
    features (which stay unchanged, incl. PC's 184.07). For each CAR diagnostic ion
    (85.03, 144.11) it emits the strongest matching peak's max-relative intensity and its
    signed ppm-offset (distinguishes a true on-center fragment from a coincidental nearby
    peak), plus a 85.03&144.11 co-occurrence channel (144.11 is ~0% in FA, so the
    conjunction is a strong CAR signal). Positive-mode gated; deterministic."""

    CAR_IONS = (85.03, 144.11)

    def __init__(self, tol_da: float = 0.02) -> None:
        super().__init__()
        self.register_buffer("centers", torch.tensor(self.CAR_IONS))      # (2,)
        self.tol = float(tol_da)
        self.n_feat = 2 * len(self.CAR_IONS) + 1     # [rel-int x2, ppm x2, cooccur x1]

    def forward(self, mz, intensity, peak_mask, precursor, polarity):
        valid = (~peak_mask)[:, :, None]                                  # (B,P,1)
        cen = self.centers[None, None, :]                                 # (1,1,2)
        match = ((mz[:, :, None] - cen).abs() <= self.tol) & valid        # (B,P,2)
        mx = (intensity * (~peak_mask).to(mz.dtype)).amax(1, keepdim=True).clamp_min(1e-9)
        rel = (intensity[:, :, None] / mx[:, :, None]) * match.to(mz.dtype)  # (B,P,2)
        idx = rel.argmax(dim=1)                                           # (B,2) strongest match
        rel_int = torch.gather(rel, 1, idx[:, None, :]).squeeze(1)        # (B,2)
        has = (rel_int > 0).to(mz.dtype)                                  # (B,2)
        strong_mz = torch.gather(mz, 1, idx)                             # (B,2)
        ppm = ((strong_mz - self.centers[None, :]) / self.centers[None, :] * 1e6) / 20.0
        ppm = ppm * has                                                   # 0 if ion absent
        cooc = (has[:, 0] * has[:, 1])[:, None]                           # (B,1)
        pos = (polarity == 1).to(mz.dtype)[:, None]                       # positive-mode gate
        return torch.cat([rel_int, ppm, cooc], dim=-1) * pos              # (B,5)


class LipNovo(nn.Module):
    """Spectrum encoder + autoregressive token decoder (+ aux mass head)."""

    def __init__(self, model_cfg: dict, vocab_size: int, pad_id: int,
                 n_adducts: int, n_polarity: int,
                 n_classes: int = 0, class_vocab_ids=None) -> None:
        super().__init__()
        self.cfg = model_cfg
        self.pad_id = pad_id
        self.encoder = SpectrumEncoder(model_cfg, n_adducts, n_polarity)
        self.decoder = TokenDecoder(model_cfg, vocab_size, pad_id)
        d = model_cfg["d_model"]
        self.mass_head = None
        if model_cfg.get("mass_head", True):
            # predict neutral mass from the precursor conditioning token (index 0)
            self.mass_head = nn.Sequential(
                nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
            # start the head near the data mean so the relative/ppm mass loss
            # begins at a moderate error (a zero-init head would imply a ~1e6 ppm
            # error and a huge early gradient). No-op for the legacy Da loss.
            init = model_cfg.get("mass_head_init", None)
            if init is not None:
                nn.init.zeros_(self.mass_head[-1].weight)
                nn.init.constant_(self.mass_head[-1].bias, float(init))
        self.adduct_head = None
        if model_cfg.get("adduct_head", True):
            # predict the adduct id from the precursor conditioning token
            self.adduct_head = nn.Sequential(
                nn.Linear(d, d), nn.GELU(), nn.Linear(d, n_adducts))
        # Discriminative class-prior head (CAR->FA / PC->SPB fix): a bidirectional,
        # full-spectrum class classifier on the precursor cond token mem[:,0] (same
        # sink as mass/adduct heads). Output = one logit per class over the 26-class
        # legend; class_vocab_ids maps legend idx -> vocab token id for decode fusion.
        # NOT zero-init (it should learn from step 0; baseline identity is guaranteed
        # by the decode lambda-gate + the loss-weight gate, both 0 in baseline cfgs).
        self.class_head = None
        self.class_ion = None
        self.class_car = None
        self.n_classes = int(n_classes)
        if model_cfg.get("class_head", False):
            if n_classes <= 0:
                raise ValueError("model.class_head=true requires n_classes>0 "
                                 "(pass n_classes/class_vocab_ids to build_model)")
            ion_dim = 0
            if model_cfg.get("class_head_ion_feats", False):  # v2: explicit ion match feats
                self.class_ion = IonMatchFeatures(
                    model_cfg.get("_diag_table", {}),
                    model_cfg.get("class_ion_tol_da", 0.02))
                ion_dim += self.class_ion.n_feat
            if model_cfg.get("class_head_car_feats", False):  # 2b: extra CAR-specific channels
                self.class_car = CarIonFeatures(model_cfg.get("class_ion_tol_da", 0.02))
                ion_dim += self.class_car.n_feat
            self.class_head = nn.Sequential(
                nn.Linear(d + ion_dim, d), nn.GELU(), nn.Linear(d, n_classes))
        if class_vocab_ids is not None:
            self.register_buffer("class_vocab_ids",
                                 torch.as_tensor(class_vocab_ids, dtype=torch.long),
                                 persistent=False)
        else:
            self.class_vocab_ids = None

    def encode(self, batch):
        mem, key_pad = self.encoder(batch)
        mem_add_mask = _additive_mask(key_pad)
        return mem, mem_add_mask

    def _ion_feats(self, mz, intensity, peak_mask, precursor, polarity):
        """Concatenated explicit ion feature vector (v2 ion-match + optional 2b CAR
        channels), or None if the head reads mem[:,0] only."""
        parts = []
        if self.class_ion is not None:
            parts.append(self.class_ion(mz, intensity, peak_mask, precursor, polarity))
        if self.class_car is not None:
            parts.append(self.class_car(mz, intensity, peak_mask, precursor, polarity))
        return torch.cat(parts, dim=-1) if parts else None

    def _class_feat(self, prec_token, mz, intensity, peak_mask, precursor, polarity):
        """Build the class-head input: precursor token, optionally concatenated with the
        explicit ion feature vector. Shared by single forward + decode."""
        f = self._ion_feats(mz, intensity, peak_mask, precursor, polarity)
        return prec_token if f is None else torch.cat([prec_token, f], dim=-1)

    @torch.no_grad()
    def class_logits_decode(self, mem, batch):
        """Class-head logits for the single-mode decode path (used by the prior fusion).
        Mirrors the single-mode forward branch (mem[:,0] + optional ion feats)."""
        if self.class_head is None:
            return None
        feat = self._class_feat(mem[:, 0], batch["mz"], batch["intensity"],
                                batch["peak_mask"], batch["precursor_mz"],
                                batch["polarity"])
        return self.class_head(feat)

    def forward(self, batch):
        mem, mem_add_mask = self.encode(batch)
        logits = self.decoder(batch["dec_in"], mem, mem_add_mask)
        if batch["mz"].dim() == 3:                      # Phase B slotted (B,S,P)
            return self._heads_slotted(batch, mem, mem_add_mask, logits)
        mass_pred = None
        if self.mass_head is not None:
            mass_pred = self.mass_head(mem[:, 0]).squeeze(-1)  # precursor token
        adduct_logits = None
        if self.adduct_head is not None:
            adduct_logits = self.adduct_head(mem[:, 0])
        class_logits = None
        if self.class_head is not None:
            feat = self._class_feat(mem[:, 0], batch["mz"], batch["intensity"],
                                    batch["peak_mask"], batch["precursor_mz"],
                                    batch["polarity"])
            class_logits = self.class_head(feat)               # (B, n_classes)
        return {"logits": logits, "mass_pred": mass_pred,
                "adduct_logits": adduct_logits, "class_logits": class_logits,
                "memory": mem, "mem_add_mask": mem_add_mask}

    def _heads_slotted(self, batch, mem, mem_add_mask, logits):
        """Slotted layout: slot s's precursor token sits at s*(N_COND+P).
        Mass (shared) = head on MEAN present precursor token; adduct = per-slot;
        class (shared) = head on the MEAN present precursor token (+ MEAN present
        ion-match vector when v2 ion feats are enabled)."""
        S, P = batch["mz"].shape[1], batch["mz"].shape[2]
        nc = self.encoder.N_COND
        prec = torch.stack([mem[:, s * (nc + P)] for s in range(S)], dim=1)  # (B,S,d)
        present = batch["slot_present"].to(prec.dtype)                       # (B,S)
        denom = present.sum(1, keepdim=True).clamp_min(1.0)
        mean_prec = (prec * present[..., None]).sum(1) / denom
        mass_pred = None
        if self.mass_head is not None:
            mass_pred = self.mass_head(mean_prec).squeeze(-1)               # (B,)
        adduct_logits = None
        if self.adduct_head is not None:
            adduct_logits = self.adduct_head(prec)                          # (B,S,A)
        class_logits = None
        if self.class_head is not None:
            feat = mean_prec
            if self.class_ion is not None or self.class_car is not None:
                fps = torch.stack([self._ion_feats(
                    batch["mz"][:, s], batch["intensity"][:, s], batch["peak_mask"][:, s],
                    batch["precursor_mz"][:, s], batch["polarity"][:, s])
                    for s in range(S)], dim=1)                              # (B,S,Fion)
                mean_fp = (fps * present[..., None]).sum(1) / denom
                feat = torch.cat([mean_prec, mean_fp], dim=-1)
            class_logits = self.class_head(feat)                            # (B, n_classes)
        return {"logits": logits, "mass_pred": mass_pred,
                "adduct_logits": adduct_logits, "class_logits": class_logits,
                "memory": mem, "mem_add_mask": mem_add_mask}

    @torch.no_grad()
    def encode_for_decode(self, batch):
        return self.encode(batch)


def build_model(cfg: dict, vocab_size: int, pad_id: int,
                n_adducts: int, n_polarity: int,
                n_classes: int = 0, class_vocab_ids=None) -> LipNovo:
    model_cfg = cfg["model"]
    # Inject the mined class-diagnostic-ion table when any feature needs it: the D3
    # encoder fingerprint (class_diag_feats) or the v2 class-head ion features
    # (class_head_ion_feats). Builds the (is_nl, center, polid) buffers.
    if (model_cfg.get("class_diag_feats") or model_cfg.get("class_head_ion_feats")) \
            and "_diag_table" not in model_cfg:
        from .grammar import load_class_diagnostic_ions
        tbl = load_class_diagnostic_ions(cfg)
        model_cfg = {**model_cfg, "_diag_table": (tbl or {}).get("classes", {})}
    return LipNovo(model_cfg, vocab_size, pad_id, n_adducts, n_polarity,
                   n_classes=n_classes, class_vocab_ids=class_vocab_ids)
