"""C3 — confidence-gated hierarchical reporting.

The model decodes class -> sum (species) -> chains (molecular). Each prediction
carries a calibrated P(correct) at the species and molecular levels (the
:mod:`model.confidence` head). Rather than always reporting the chain-resolved
answer (often wrong on messy spectra), we DEMOTE each prediction to the most
specific tier it is confident about — matching lipidomics reporting tiers
(class / species / molecular). This trades specificity for usable precision and
lets the pipeline abstain/route at the resolvable level.

Given dumped decode records (with ``class_correct``/``species_correct``/
``molecular_correct`` + the confidence features) and a trained ``confidence.pt``,
:func:`hierarchical_report` computes, per operating point, the tier distribution
and the accuracy AT the assigned tier (usable precision).
"""

from __future__ import annotations

import numpy as np
import torch

from .model.confidence import ConfidenceHead, FeatureScaler, featurize


def load_confidence(path: str, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    ccfg = ckpt["cfg"]
    n_feat = len(ckpt["features"])
    head = ConfidenceHead(n_feat, ccfg["hidden"], ccfg["layers"], ccfg["dropout"])
    head.load_state_dict(ckpt["state"]); head.eval()
    scaler = FeatureScaler(ckpt["scaler_mean"], ckpt["scaler_std"])
    return head, scaler, float(ckpt["t_species"]), float(ckpt["t_molecular"])


def confidence_probs(records, conf_path, device: str = "cpu"):
    """Return calibrated (p_species, p_molecular) arrays for the records."""
    head, scaler, t_sp, t_mol = load_confidence(conf_path, device)
    X = scaler.transform(np.stack([featurize(r) for r in records]))
    with torch.no_grad():
        lsp, lmol = head(torch.tensor(X, dtype=torch.float32))
    sig = lambda z, t: 1.0 / (1.0 + np.exp(-z / t))
    return sig(lsp.numpy(), t_sp), sig(lmol.numpy(), t_mol)


def assign_tiers(records, p_sp, p_mol, t_mol: float, t_sp: float):
    """Per-record (tier, correct_at_tier, low_conf). The floor is SPECIES: a
    prediction is reported at molecular when confident, otherwise demoted to
    species (never to class). When the species confidence is also below ``t_sp``
    the species call is still emitted but FLAGGED low-confidence."""
    tiers, correct, low_conf = [], [], []
    for r, ps, pm in zip(records, p_sp, p_mol):
        if pm >= t_mol:
            tiers.append("molecular"); correct.append(r["molecular_correct"])
            low_conf.append(False)
        else:
            tiers.append("species"); correct.append(r["species_correct"])
            low_conf.append(bool(ps < t_sp))
    return tiers, np.asarray(correct, dtype=np.float32), np.asarray(low_conf, dtype=bool)


def _tier_breakdown(tiers, correct, low_conf):
    n = len(tiers)
    tiers = np.asarray(tiers)
    out = {}
    mol = tiers == "molecular"
    sp = tiers == "species"
    groups = {"molecular": mol,
              "species_confident": sp & ~low_conf,
              "species_lowconf": sp & low_conf}
    for name, sel in groups.items():
        idx = np.where(sel)[0]
        out[name] = {"coverage": len(idx) / max(n, 1),
                     "accuracy": float(correct[idx].mean()) if len(idx) else float("nan"),
                     "n": int(len(idx))}
    out["usable_precision"] = float(correct.mean())   # correct at assigned tier
    mol_i = np.where(mol)[0]
    out["molecular_yield"] = float(correct[mol_i].sum()) / max(n, 1) if len(mol_i) else 0.0
    return out


def hierarchical_report(records, conf_path, grid=None, device: str = "cpu"):
    """Sweep operating points; return flat baseline + per-(t_mol,t_sp) breakdown."""
    p_sp, p_mol = confidence_probs(records, conf_path, device)
    y_cls = np.array([r.get("class_correct", 0) for r in records], np.float32)
    y_sp = np.array([r["species_correct"] for r in records], np.float32)
    y_mol = np.array([r["molecular_correct"] for r in records], np.float32)
    flat = {"n": len(records), "class_acc": float(y_cls.mean()),
            "species_acc": float(y_sp.mean()), "molecular_acc": float(y_mol.mean())}

    grid = grid or [(0.5, 0.5), (0.7, 0.6), (0.8, 0.7), (0.9, 0.8), (0.95, 0.9)]
    points = []
    for t_mol, t_sp in grid:
        tiers, correct, low_conf = assign_tiers(records, p_sp, p_mol, t_mol, t_sp)
        b = _tier_breakdown(tiers, correct, low_conf)
        b["t_mol"] = t_mol; b["t_sp"] = t_sp
        points.append(b)
    return {"flat": flat, "points": points}


def print_hierarchical(report, group: str = "all") -> None:
    f = report["flat"]
    print(f"\n[{group}] n={f['n']}  FLAT acc: class {f['class_acc']:.3f}  "
          f"species {f['species_acc']:.3f}  molecular {f['molecular_acc']:.3f}")
    print(f"  (tier floor = species; sp(low) = reported as species but flagged low-confidence)")
    print(f"{'t_mol':>6}{'t_sp':>6} | {'mol cov/acc':>16}{'sp(conf) cov/acc':>18}"
          f"{'sp(low) cov/acc':>18} | {'usable_prec':>12}{'mol_yield':>10}")
    for p in report["points"]:
        m, sc, sl = p["molecular"], p["species_confident"], p["species_lowconf"]
        print(f"{p['t_mol']:>6.2f}{p['t_sp']:>6.2f} | "
              f"{m['coverage']:>6.2f}/{m['accuracy']:<8.3f}"
              f"{sc['coverage']:>8.2f}/{sc['accuracy']:<8.3f}"
              f"{sl['coverage']:>8.2f}/{sl['accuracy']:<8.3f} | "
              f"{p['usable_precision']:>12.3f}{p['molecular_yield']:>10.3f}")
