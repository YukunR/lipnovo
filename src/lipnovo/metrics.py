"""Evaluation metrics: species / molecular-species / class accuracy, calibration."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .data.targets import Composition


def seq_exact(pred_toks: list[str], gold_toks: list[str]) -> bool:
    return pred_toks == gold_toks


def species_match(pred: Composition, gold: Composition) -> bool:
    return pred.species_key() == gold.species_key()


def molecular_match(pred: Composition, gold: Composition) -> bool:
    return pred.molecular_key() == gold.molecular_key()


def class_match(pred: Composition, gold: Composition) -> bool:
    return pred.lipid_class == gold.lipid_class and pred.lipid_class is not None


class MetricAccumulator:
    """Aggregates accuracies, optionally split by a categorical key (e.g. source)."""

    def __init__(self) -> None:
        self.counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def add(self, pred: Composition, gold: Composition, pred_toks, gold_toks,
            group: str = "all", mass_ok: bool | None = None,
            adduct_ok: bool | None = None, extra_groups: list[str] | None = None) -> None:
        cm = class_match(pred, gold)
        sp = species_match(pred, gold)
        mol = molecular_match(pred, gold)
        seq = seq_exact(pred_toks, gold_toks)
        groups = ["all", group]
        if extra_groups:
            groups += extra_groups
        for g in groups:
            c = self.counts[g]
            c["n"] += 1
            c["class"] += cm
            c["species"] += sp
            c["molecular"] += mol
            c["seq"] += seq
            # chain_split: molecular correct GIVEN species correct (isolates the
            # chain-split dimension the precursor mass is blind to).
            c["mol_and_sp"] += int(sp and mol)
            if mass_ok is not None:
                c["mass_ok"] += bool(mass_ok)
                # C<->DB swap (mass-blind species error): class right & on the gold
                # mass shell (mass_ok) but species wrong, at equal ox & chain count,
                # differing only in the (C,DB) totals. denom = class-correct rows.
                c["cdb_denom"] += int(cm)
                cdb = (cm and not sp and bool(mass_ok)
                       and pred.total_ox == gold.total_ox
                       and len(pred.chains) == len(gold.chains)
                       and (pred.total_c != gold.total_c
                            or pred.total_db != gold.total_db))
                c["cdb_swap"] += int(cdb)
            if adduct_ok is not None:
                c["adduct_n"] += 1
                c["adduct_ok"] += bool(adduct_ok)

    def report(self) -> dict:
        out = {}
        for g, c in self.counts.items():
            n = max(c["n"], 1)
            out[g] = {
                "n": c["n"],
                "class_acc": c["class"] / n,
                "species_acc": c["species"] / n,
                "molecular_acc": c["molecular"] / n,
                "seq_exact": c["seq"] / n,
                "mass_ok": c["mass_ok"] / n,
                "adduct_acc": c["adduct_ok"] / max(c["adduct_n"], 1),
                # mass-blind diagnostics (A4 targets these)
                "chain_split_acc": c["mol_and_sp"] / max(c["species"], 1),
                "cdb_swap_rate": c["cdb_swap"] / max(c["cdb_denom"], 1),
            }
        return out


def expected_calibration_error(conf: np.ndarray, correct: np.ndarray,
                               n_bins: int = 10) -> float:
    """Standard ECE over equal-width confidence bins."""
    conf = np.asarray(conf); correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0:
            continue
        ece += (m.sum() / n) * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def accuracy_vs_coverage(conf: np.ndarray, correct: np.ndarray,
                         thresholds=None) -> list[tuple[float, float, float]]:
    """Return (threshold, coverage, accuracy-among-kept) for each threshold."""
    conf = np.asarray(conf); correct = np.asarray(correct, dtype=float)
    if thresholds is None:
        thresholds = np.linspace(0, 0.95, 20)
    out = []
    n = len(conf)
    for th in thresholds:
        keep = conf >= th
        cov = keep.mean() if n else 0.0
        acc = correct[keep].mean() if keep.any() else float("nan")
        out.append((float(th), float(cov), float(acc)))
    return out
