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
        mass_pred = None
        if self.mass_head is not None:
            mass_pred = self.mass_head(mem[:, 0]).squeeze(-1)  # precursor token
        adduct_logits = None
        if self.adduct_head is not None:
            adduct_logits = self.adduct_head(mem[:, 0])
        return {"logits": logits, "mass_pred": mass_pred,
                "adduct_logits": adduct_logits, "memory": mem,
                "mem_add_mask": mem_add_mask}

    @torch.no_grad()
    def encode_for_decode(self, batch):
        return self.encode(batch)


def build_model(cfg: dict, vocab_size: int, pad_id: int,
                n_adducts: int, n_polarity: int) -> LipNovo:
    return LipNovo(cfg["model"], vocab_size, pad_id, n_adducts, n_polarity)
