"""Small rescoring MLP that maps decode features to a calibrated P(correct)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

# Feature order produced by ``featurize`` and the evaluate dump.
FEATURES = ["logprob_norm", "logprob", "ppm_abs", "mass_ok", "beam_gap",
            "n_peaks_log", "n_chains", "adduct_prob"]


def featurize(rec: dict) -> np.ndarray:
    """Turn one decode record into the fixed feature vector (robust to NaNs)."""
    ppm = rec.get("ppm", float("nan"))
    ppm_abs = abs(ppm) if np.isfinite(ppm) else 50.0   # missing/large -> cap
    ppm_abs = min(ppm_abs, 50.0)
    aprob = rec.get("adduct_prob", float("nan"))
    aprob = float(aprob) if np.isfinite(aprob) else 0.0
    return np.array([
        rec.get("logprob_norm", 0.0),
        rec.get("logprob", 0.0),
        ppm_abs,
        float(rec.get("mass_ok", 0)),
        rec.get("beam_gap", 0.0),
        np.log1p(rec.get("n_peaks", 0)),
        float(rec.get("n_chains", 0)),
        aprob,
    ], dtype=np.float32)


class ConfidenceHead(nn.Module):
    """MLP -> logit of P(correct). Two output heads: species & molecular."""

    def __init__(self, in_dim: int, hidden: int, layers: int, dropout: float) -> None:
        super().__init__()
        blocks = []
        d = in_dim
        for _ in range(layers):
            blocks += [nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout)]
            d = hidden
        self.body = nn.Sequential(*blocks)
        self.species = nn.Linear(d, 1)
        self.molecular = nn.Linear(d, 1)

    def forward(self, x):
        h = self.body(x)
        return self.species(h).squeeze(-1), self.molecular(h).squeeze(-1)


class FeatureScaler:
    """Standardizes features; persisted alongside the head."""

    def __init__(self, mean, std):
        self.mean = np.asarray(mean, np.float32)
        self.std = np.asarray(std, np.float32)
        self.std[self.std < 1e-6] = 1.0

    @classmethod
    def fit(cls, X):
        return cls(X.mean(0), X.std(0))

    def transform(self, X):
        return (X - self.mean) / self.std


class TemperatureScaler:
    """Single-parameter calibration on logits (fit by minimizing NLL)."""

    def __init__(self, t: float = 1.0):
        self.t = t

    def fit(self, logits: np.ndarray, labels: np.ndarray, iters: int = 200):
        lg = torch.tensor(logits, dtype=torch.float32)
        y = torch.tensor(labels, dtype=torch.float32)
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=iters)
        bce = nn.BCEWithLogitsLoss()

        def closure():
            opt.zero_grad()
            loss = bce(lg / log_t.exp(), y)
            loss.backward()
            return loss
        opt.step(closure)
        self.t = float(log_t.exp().item())
        return self

    def prob(self, logits: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-logits / self.t))
