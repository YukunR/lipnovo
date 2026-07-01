"""Grouped fit-train / DEV / locked-test split builder + giant-component audit (v5).

The accuracy metrics key on ``species_key`` / ``molecular_key`` (class +
composition), and most val/test compositions recur in train — so the existing
split mixes memorization with generalization. v5 needs leakage-free selection and
final-test sets: partition by **connected components** over InChIKey AND
species_key so no InChIKey or species_key ever crosses fit-train / DEV / test.

Design (confirmed): pool train+val+test; the components that contain the
EXPERIMENTAL val/test rows are the candidate pool. A TARGETED subset of those
components is routed to DEV and to a locked grouped TEST; the rest stay in
fit-train (so most experimental breadth is retained). Train rows that are leaked
twins of a DEV/TEST component are DROPPED from fit-train. Scarce classes (CAR)
are budgeted by COMPONENT count, not spectrum rows: CAR's ~15 experimental
components are split DEV / TEST / fit-train, with TEST CAR rows >= DEV CAR rows.

AUDIT-FIRST (the plan's STOP gate): refuses to ``--emit`` if any component
exceeds ``--max-comp-frac`` of the pool (a giant component would make a
stratified DEV impossible — revisit grouping, never force-cut).

Roles in the emitted manifest (``grouped_split.json``), as row-index lists into
each split's processed-shard order (== raw JSONL order):
  dev / test  : leakage-free EXPERIMENTAL rows (val/test origin) for selection / final.
  drop_train  : train rows that are leaked twins of a DEV/TEST component.
  fit_train   : everything else (derived as the complement) — all three origins.
  dev_fold    : per DEV row, 0=calibration / 1=select (grouped by component).

Usage::

    python scripts/20_build_grouped_dev.py --config configs/v5-base.yaml            # audit
    python scripts/20_build_grouped_dev.py --config configs/v5-base.yaml --emit      # write manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config, iter_jsonl                   # noqa: E402

SPLITS = ("train", "val", "test")
SCARCE = ("CAR",)          # budgeted by component, not rows


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def add(self, x: str) -> None:
        self.parent.setdefault(x, x)

    def find(self, x: str) -> str:
        p = self.parent
        r = x
        while p[r] != r:
            r = p[r]
        while p[x] != r:
            p[x], x = r, p[x]
        return r

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def _species_node(rec: dict) -> str:
    lab = rec.get("label") or {}
    tt = lab.get("target_tokens") or []
    cls = lab.get("lipid_class")
    try:
        si = tt.index("<SUM>")
        ints, j = [], si + 1
        while j < len(tt) and tt[j].isdigit() and len(ints) < 3:
            ints.append(int(tt[j])); j += 1
    except ValueError:
        ints = []
    tc = ints[0] if len(ints) > 0 else None
    tdb = ints[1] if len(ints) > 1 else None
    tox = ints[2] if len(ints) > 2 else 0
    return f"S|{cls}|{tc}|{tdb}|{tox}"


def _scan(curated: Path):
    """Union-find over InChIKey/species nodes; return (uf, rows)."""
    uf = UnionFind()
    rows = []  # dict per row
    for split in SPLITS:
        for idx, rec in enumerate(iter_jsonl(curated / f"{split}.jsonl")):
            sp = _species_node(rec)
            uf.add(sp)
            ik = rec.get("inchikey")
            if ik:
                node = "I|" + ik
                uf.add(node)
                uf.union(node, sp)
            else:
                node = sp
            lab = rec.get("label") or {}
            rows.append({"split": split, "idx": idx, "node": node,
                         "cls": lab.get("lipid_class"),
                         "source": rec.get("source"),
                         "polarity": rec.get("polarity")})
    # resolve final component id per row
    for r in rows:
        r["comp"] = uf.find(r["node"])
    return uf, rows


def _component_table(rows):
    """comp -> {n_train, n_exp, classes:Counter, exp_rows:[row...]}."""
    comps = defaultdict(lambda: {"n_train": 0, "n_exp": 0,
                                 "classes": Counter(), "exp_rows": []})
    for r in rows:
        c = comps[r["comp"]]
        if r["split"] == "train":
            c["n_train"] += 1
        else:
            c["n_exp"] += 1
            c["classes"][r["cls"]] += 1
            c["exp_rows"].append(r)
    return comps


def audit(rows, comps, max_comp_frac: float) -> bool:
    n = len(rows)
    sizes = np.array(sorted(
        (c["n_train"] + c["n_exp"] for c in comps.values()), reverse=True))
    largest = int(sizes[0]); frac = largest / n
    print(f"\n=== GROUPED-SPLIT AUDIT (pool=train+val+test) ===")
    print(f"rows={n}  components={len(sizes)}")
    print(f"largest component={largest} rows ({100*frac:.2f}% of pool)")
    print(f"top-10 sizes={sizes[:10].tolist()}")
    print(f"size quantiles 50/90/99/99.9% = "
          f"{np.percentile(sizes,[50,90,99,99.9]).round(1).tolist()}")
    exp_comps = [k for k, c in comps.items() if c["n_exp"] > 0]
    print(f"experimental components={len(exp_comps)}")
    for tgt in ("CAR", "PC", "PE", "SM", "TG"):
        cc = [k for k in exp_comps if comps[k]["classes"].get(tgt, 0) > 0]
        nr = sum(comps[k]["classes"].get(tgt, 0) for k in cc)
        print(f"  {tgt}: {len(cc)} exp components, {nr} exp rows")
    ok = frac <= max_comp_frac
    print(f"GIANT-COMPONENT CHECK (<= {max_comp_frac:.1%}): "
          f"{'PASS' if ok else 'FAIL — revisit grouping (do NOT force-cut)'}")
    return ok


def _dominant_exp_class(comp) -> str:
    return comp["classes"].most_common(1)[0][0] if comp["classes"] else "?"


def assign(comps, rng, dev_frac: float, test_frac: float,
           car_dev_frac: float, car_test_frac: float):
    """Component -> role in {dev, test, fit}, balanced PER dominant class.

    Each class's experimental components are split across dev/test/fit toward
    target row fractions (biggest components placed first, to the most-deficient
    role) so every well-populated class has power on BOTH dev and test. Scarce
    classes (CAR) use higher dev/test fractions with test>=dev. Non-experimental
    components are implicitly 'fit'.
    """
    role = {}
    exp = [k for k, c in comps.items() if c["n_exp"] > 0]
    by_class = defaultdict(list)
    for k in exp:
        by_class[_dominant_exp_class(comps[k])].append(k)

    for cls, ks in by_class.items():
        # tie-break by a seeded jitter so equal-size components don't always
        # fall the same way across classes
        ks.sort(key=lambda k: (comps[k]["n_exp"], rng.random()), reverse=True)
        if cls in SCARCE:
            df, tf = car_dev_frac, car_test_frac
        else:
            df, tf = dev_frac, test_frac
        ff = max(0.0, 1.0 - df - tf)
        dev_r = test_r = fit_r = 0.0
        for k in ks:
            ne = comps[k]["n_exp"]
            tot = dev_r + test_r + fit_r + ne
            deficit = {"dev": df * tot - dev_r,
                       "test": tf * tot - test_r,
                       "fit": ff * tot - fit_r}
            # for scarce classes, prefer 'test' on ties so test>=dev
            r = max(deficit, key=lambda kk: (deficit[kk],
                                             1 if (cls in SCARCE and kk == "test") else 0))
            role[k] = r
            if r == "dev": dev_r += ne
            elif r == "test": test_r += ne
            else: fit_r += ne
    for k in exp:
        role.setdefault(k, "fit")
    return role


def _dev_folds(comps, role, rng):
    """Assign each DEV component to fold 0 (calibration) or 1 (select),
    STRATIFIED by dominant class so scarce classes (CAR, PC) appear in BOTH folds
    (else the select fold can end up with zero CAR and no power to measure it)."""
    dev_comps = [k for k, r in role.items() if r == "dev"]
    by_class = defaultdict(list)
    for k in dev_comps:
        by_class[_dominant_exp_class(comps[k])].append(k)
    fold = {}
    for cls, ks in by_class.items():
        ks.sort(key=lambda k: (comps[k]["n_exp"], rng.random()), reverse=True)
        cal = sel = 0
        for k in ks:                           # balance rows across folds within the class
            ne = comps[k]["n_exp"]
            if cal <= sel:
                fold[k] = 0; cal += ne
            else:
                fold[k] = 1; sel += ne
    return fold


def emit(rows, comps, role, fold, out_path: Path, seed: int):
    dev = {"val": [], "test": []}
    test = {"val": [], "test": []}
    drop_train = []
    dev_fold = {"val": [], "test": []}
    dev_comp = {"val": [], "test": []}     # integer component id per DEV row (cluster bootstrap)
    test_comp = {"val": [], "test": []}    # integer component id per TEST row
    comp_id = {}                           # component root -> dense int id

    def _cid(root):
        if root not in comp_id:
            comp_id[root] = len(comp_id)
        return comp_id[root]
    for r in rows:
        rl = role.get(r["comp"], "fit")
        if r["split"] == "train":
            if rl in ("dev", "test"):
                drop_train.append(r["idx"])           # leaked twin
            continue
        # val/test origin (experimental)
        if rl == "dev":
            dev[r["split"]].append(r["idx"])
            dev_fold[r["split"]].append(int(fold.get(r["comp"], 1)))
            dev_comp[r["split"]].append(_cid(r["comp"]))
        elif rl == "test":
            test[r["split"]].append(r["idx"])
            test_comp[r["split"]].append(_cid(r["comp"]))
        # rl == 'fit' -> experimental row used as fit-train (complement)
    n = {s: sum(1 for r in rows if r["split"] == s) for s in SPLITS}
    payload = {
        "version": 1, "policy": "both", "pool": "all", "seed": seed,
        "n": n, "dev": dev, "test": test, "drop_train": drop_train,
        "dev_fold": dev_fold, "dev_comp": dev_comp, "test_comp": test_comp,
    }
    payload["hash"] = hashlib.sha1(
        json.dumps({k: payload[k] for k in ("dev", "test", "drop_train")},
                   sort_keys=True).encode()).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")

    # report
    def _cls_counts(role_name):
        cnt = Counter()
        for r in rows:
            if r["split"] in ("val", "test") and role.get(r["comp"]) == role_name:
                cnt[r["cls"]] += 1
        return cnt
    dev_n = len(dev["val"]) + len(dev["test"])
    test_n = len(test["val"]) + len(test["test"])
    fit_exp = sum(1 for r in rows if r["split"] in ("val", "test")
                  and role.get(r["comp"], "fit") == "fit")
    print(f"\n=== EMITTED {out_path} (hash {payload['hash'][:12]}) ===")
    print(f"DEV experimental rows={dev_n}  TEST={test_n}  fit-train experimental={fit_exp}")
    print(f"dropped train twins={len(drop_train)} "
          f"({100*len(drop_train)/n['train']:.1f}% of train)")
    print(f"fit-train total ~ {n['train']-len(drop_train)+fit_exp}")
    for tgt in ("CAR", "PC", "PE", "SM", "TG"):
        print(f"  {tgt}: DEV={_cls_counts('dev')[tgt]}  TEST={_cls_counts('test')[tgt]}  "
              f"fit={_cls_counts('fit')[tgt]}")
    cf = Counter(fold[k] for k in fold)
    print(f"DEV folds (by component): cal={cf[0]} select={cf[1]} components")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4-base.yaml")
    ap.add_argument("--max-comp-frac", type=float, default=0.05)
    ap.add_argument("--dev-frac", type=float, default=0.20,
                    help="per-class row fraction to DEV for bulk classes")
    ap.add_argument("--test-frac", type=float, default=0.20,
                    help="per-class row fraction to TEST for bulk classes")
    ap.add_argument("--car-dev-frac", type=float, default=0.35)
    ap.add_argument("--car-test-frac", type=float, default=0.45)
    ap.add_argument("--seed", type=int, default=20250630)
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--out", default="data_processed/grouped_split.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    curated = Path(cfg["data"]["curated_dir"])
    uf, rows = _scan(curated)
    comps = _component_table(rows)
    ok = audit(rows, comps, args.max_comp_frac)

    if not args.emit:
        print("\n(audit only; pass --emit after reviewing to write the split manifest)")
        return
    if not ok:
        print("\nRefusing to --emit: giant-component check FAILED. Revisit grouping.")
        sys.exit(2)

    rng = np.random.default_rng(args.seed)
    role = assign(comps, rng, args.dev_frac, args.test_frac,
                  args.car_dev_frac, args.car_test_frac)
    fold = _dev_folds(comps, role, rng)
    emit(rows, comps, role, fold, Path(args.out), args.seed)


if __name__ == "__main__":
    main()
