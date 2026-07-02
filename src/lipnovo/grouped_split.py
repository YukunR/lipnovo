"""Loader for the v5 grouped fit-train / DEV / locked-test split.

The manifest (``data_processed/grouped_split.json``, built by
``scripts/20_build_grouped_dev.py``) stores, as row-index lists into each
split's processed-shard order:

  dev / test   : leakage-free EXPERIMENTAL rows (val/test origin) for selection / final.
  drop_train   : train rows that are leaked twins of a DEV/TEST component.
  dev_fold     : per DEV row, 0=calibration / 1=select (grouped by component).

fit-train is the COMPLEMENT: train rows minus ``drop_train``, plus the val/test
rows that fall in neither ``dev`` nor ``test`` (their component stayed in
fit-train). Every consumer (diag-ion mining, training loader, eval) resolves its
row membership through this module so the leakage discipline is enforced once.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def load_grouped_split(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def role_rows(split_d: dict, role: str, split: str) -> np.ndarray:
    """Row indices assigned to ``role`` ('dev'|'test') within ``split``."""
    return np.asarray(split_d[role].get(split, []), dtype=np.int64)


def fit_train_mask(split_d: dict, split: str, n: int) -> np.ndarray:
    """Boolean ``(n,)`` mask: rows of ``split`` usable as fit-train.

    train: all rows except ``drop_train``. val/test: all rows except those
    assigned to ``dev`` or ``test`` (the fit-role experimental remainder).
    """
    m = np.ones(n, dtype=bool)
    if split == "train":
        d = np.asarray(split_d.get("drop_train", []), dtype=np.int64)
        if d.size:
            m[d] = False
    else:
        for role in ("dev", "test"):
            idx = role_rows(split_d, role, split)
            if idx.size:
                m[idx] = False
    return m


def dev_fold_map(split_d: dict, split: str) -> dict[int, int]:
    """``{row_idx: fold}`` for DEV rows of ``split`` (0=calibration, 1=select)."""
    idx = role_rows(split_d, "dev", split)
    folds = split_d.get("dev_fold", {}).get(split, [])
    return {int(i): int(f) for i, f in zip(idx.tolist(), folds)}


def dev_comp_map(split_d: dict, split: str) -> dict[int, int]:
    """``{row_idx: component_id}`` for DEV rows of ``split`` (for cluster bootstrap)."""
    idx = role_rows(split_d, "dev", split)
    comp = split_d.get("dev_comp", {}).get(split, [])
    return {int(i): int(c) for i, c in zip(idx.tolist(), comp)}


def test_comp_map(split_d: dict, split: str) -> dict[int, int]:
    """``{row_idx: component_id}`` for locked-TEST rows of ``split``."""
    idx = role_rows(split_d, "test", split)
    comp = split_d.get("test_comp", {}).get(split, [])
    return {int(i): int(c) for i, c in zip(idx.tolist(), comp)}


# ---------------------------------------------------------------------------
# v6: three-axis (cross_structure / cross_source / strict) accessors
# ---------------------------------------------------------------------------
def axis_rows(split_d: dict, axis: str, role: str, split: str) -> np.ndarray:
    """Row indices for ``axis`` ('cross_structure'|'cross_source'|'strict'),
    ``role`` ('dev'|'test'), within ``split`` (v6 manifest, schema >= 2)."""
    return np.asarray(split_d.get("axes", {}).get(axis, {}).get(role, {}).get(split, []),
                      dtype=np.int64)


def row_group_map(split_d: dict, axis: str, split: str) -> dict[int, str]:
    """``{row_idx: group_id}`` for ``axis`` within ``split`` — the clustered-bootstrap
    unit (component for cross_structure, lab for cross_source, comp|lab for strict)."""
    g = split_d.get("row_group", {}).get(axis, {}).get(split, {})
    return {int(k): v for k, v in g.items()}


def _all_axis_rows(split_d: dict, split: str) -> np.ndarray:
    """Every held-out eval row (all axes, dev+test) of ``split`` — excluded from fit."""
    out: list[int] = []
    for axis in split_d.get("axes", {}):
        for role in ("dev", "test"):
            out.extend(split_d["axes"][axis][role].get(split, []))
    return np.asarray(sorted(set(out)), dtype=np.int64)


def fit_train_mask_v6(split_d: dict, split: str, n: int,
                      car_fit_treatment: str = "cleanCAR") -> np.ndarray:
    """Boolean ``(n,)`` fit-train mask for the v6 three-axis manifest.

    Excludes, for every split: all held-out eval rows (cross_structure /
    cross_source / strict, dev+test), the mirror-leak extras, and — for train —
    the leaked structural twins (``drop_train``). When ``car_fit_treatment`` is
    ``"cleandrop"`` the re-mined CAR treatment set (``fit_car_new``) is also
    removed, so the baseline never sees the added independent-lab CAR.
    """
    m = np.ones(n, dtype=bool)

    def _off(idxs):
        a = np.asarray(idxs, dtype=np.int64)
        if a.size:
            m[a] = False

    if split == "train":
        _off(split_d.get("drop_train", []))
    _off(_all_axis_rows(split_d, split))
    _off(split_d.get("mc_exclude", {}).get(split, []))
    if car_fit_treatment == "cleandrop":
        _off(split_d.get("fit_car_new", {}).get(split, []))
    return m
