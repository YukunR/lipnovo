"""Train and calibrate the confidence head from dumped decode predictions.

Consumes the ``--dump`` JSON produced by ``evaluate`` (run on ``val``), splits it
into fit / held-out calibration parts, trains the two-head MLP, calibrates each
head with temperature scaling, and reports ECE + accuracy-vs-coverage.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .model.confidence import (
    ConfidenceHead, FeatureScaler, TemperatureScaler, featurize, FEATURES)
from .metrics import expected_calibration_error, accuracy_vs_coverage


def train_confidence(cfg: dict, dump_path: str, device: str = "cpu",
                     seed: int = 0) -> dict:
    ccfg = cfg["confidence"]
    out_dir = Path(ccfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    records = json.loads(Path(dump_path).read_text())
    if len(records) < 50:
        raise SystemExit(f"Too few records ({len(records)}) to train confidence.")

    X = np.stack([featurize(r) for r in records])
    y_sp = np.array([r["species_correct"] for r in records], np.float32)
    y_mol = np.array([r["molecular_correct"] for r in records], np.float32)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    cut = int(0.7 * len(X))
    fit_i, cal_i = idx[:cut], idx[cut:]

    scaler = FeatureScaler.fit(X[fit_i])
    Xs = scaler.transform(X)
    device = torch.device(device)
    head = ConfidenceHead(X.shape[1], ccfg["hidden"], ccfg["layers"], ccfg["dropout"]).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=ccfg["lr"])
    bce = nn.BCEWithLogitsLoss()

    Xt = torch.tensor(Xs[fit_i], device=device)
    ysp = torch.tensor(y_sp[fit_i], device=device)
    ymol = torch.tensor(y_mol[fit_i], device=device)
    bs = ccfg["batch_size"]
    head.train()
    for ep in range(ccfg["epochs"]):
        perm = torch.randperm(len(Xt), device=device)
        for s in range(0, len(Xt), bs):
            b = perm[s:s + bs]
            opt.zero_grad()
            lsp, lmol = head(Xt[b])
            loss = bce(lsp, ysp[b]) + bce(lmol, ymol[b])
            loss.backward(); opt.step()

    # calibrate on held-out part
    head.eval()
    with torch.no_grad():
        lsp, lmol = head(torch.tensor(Xs[cal_i], device=device))
    lsp = lsp.cpu().numpy(); lmol = lmol.cpu().numpy()
    ts_sp = TemperatureScaler().fit(lsp, y_sp[cal_i])
    ts_mol = TemperatureScaler().fit(lmol, y_mol[cal_i])
    p_sp = ts_sp.prob(lsp); p_mol = ts_mol.prob(lmol)

    ece_sp = expected_calibration_error(p_sp, y_sp[cal_i])
    ece_mol = expected_calibration_error(p_mol, y_mol[cal_i])
    cov_sp = accuracy_vs_coverage(p_sp, y_sp[cal_i])
    cov_mol = accuracy_vs_coverage(p_mol, y_mol[cal_i])

    torch.save({"state": head.state_dict(),
                "scaler_mean": scaler.mean, "scaler_std": scaler.std,
                "t_species": ts_sp.t, "t_molecular": ts_mol.t,
                "features": FEATURES, "cfg": ccfg}, out_dir / "confidence.pt")

    summary = {
        "n_records": len(X), "n_calib": len(cal_i),
        "base_species_acc": float(y_sp.mean()), "base_molecular_acc": float(y_mol.mean()),
        "ece_species": ece_sp, "ece_molecular": ece_mol,
        "coverage_species": cov_sp, "coverage_molecular": cov_mol,
        "temperature_species": ts_sp.t, "temperature_molecular": ts_mol.t,
    }
    (out_dir / "confidence_report.json").write_text(json.dumps(summary, indent=2))
    return summary


def print_summary(s: dict) -> None:
    print(f"records={s['n_records']} calib={s['n_calib']}")
    print(f"base species acc {s['base_species_acc']:.3f} | molecular {s['base_molecular_acc']:.3f}")
    print(f"ECE species {s['ece_species']:.3f} (T={s['temperature_species']:.2f}) | "
          f"molecular {s['ece_molecular']:.3f} (T={s['temperature_molecular']:.2f})")
    print("\nspecies accuracy-vs-coverage (threshold, coverage, accuracy):")
    for th, cov, acc in s["coverage_species"][::4]:
        print(f"  th={th:.2f}  cov={cov:.3f}  acc={acc:.3f}")
