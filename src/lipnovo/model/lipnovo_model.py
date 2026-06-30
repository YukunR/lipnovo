"""Full LipNovo encoder-decoder model."""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import SpectrumEncoder, _additive_mask
from .decoder import TokenDecoder


class LipNovo(nn.Module):
    """Spectrum encoder + autoregressive token decoder (+ aux mass head)."""

    def __init__(self, model_cfg: dict, vocab_size: int, pad_id: int,
                 n_adducts: int, n_polarity: int) -> None:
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

    def encode(self, batch):
        mem, key_pad = self.encoder(batch)
        mem_add_mask = _additive_mask(key_pad)
        return mem, mem_add_mask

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
        return {"logits": logits, "mass_pred": mass_pred,
                "adduct_logits": adduct_logits, "memory": mem,
                "mem_add_mask": mem_add_mask}

    def _heads_slotted(self, batch, mem, mem_add_mask, logits):
        """Slotted layout: slot s's precursor token sits at s*(N_COND+P).
        Mass (shared) = head on MEAN present precursor token; adduct = per-slot."""
        S, P = batch["mz"].shape[1], batch["mz"].shape[2]
        nc = self.encoder.N_COND
        prec = torch.stack([mem[:, s * (nc + P)] for s in range(S)], dim=1)  # (B,S,d)
        present = batch["slot_present"].to(prec.dtype)                       # (B,S)
        mass_pred = None
        if self.mass_head is not None:
            mean_prec = (prec * present[..., None]).sum(1) / present.sum(1, keepdim=True).clamp_min(1.0)
            mass_pred = self.mass_head(mean_prec).squeeze(-1)               # (B,)
        adduct_logits = None
        if self.adduct_head is not None:
            adduct_logits = self.adduct_head(prec)                          # (B,S,A)
        return {"logits": logits, "mass_pred": mass_pred,
                "adduct_logits": adduct_logits, "memory": mem,
                "mem_add_mask": mem_add_mask}

    @torch.no_grad()
    def encode_for_decode(self, batch):
        return self.encode(batch)


def build_model(cfg: dict, vocab_size: int, pad_id: int,
                n_adducts: int, n_polarity: int) -> LipNovo:
    model_cfg = cfg["model"]
    # D3: inject the mined class-diagnostic-ion table so the encoder's fingerprint
    # feature can build its buffers. Only when the feature is enabled.
    if model_cfg.get("class_diag_feats") and "_diag_table" not in model_cfg:
        from .grammar import load_class_diagnostic_ions
        tbl = load_class_diagnostic_ions(cfg)
        model_cfg = {**model_cfg, "_diag_table": (tbl or {}).get("classes", {})}
    return LipNovo(model_cfg, vocab_size, pad_id, n_adducts, n_polarity)
