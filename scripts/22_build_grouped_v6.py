"""v6 grouped split: three leakage-free axes for cross-structure / cross-source / strict.

Builds on the v5 grouped-split idea (Union-Find over InChIKey + species_key so no
structure crosses fit/eval) and adds provenance-aware holdout for the scarce CAR
class, whose v6 corpus now spans ~16 independent labs.

For the holdout class (CAR) each row has a structure component ``c`` and a
canonical lab ``l``. We hold out a set of structure components ``S`` (=S_dev∪S_test)
and a set of real experimental labs ``L`` (=L_dev∪L_test), giving a 2x2 partition::

              lab∉L (seen)        lab∈L (unseen)
   spec∉S     fit-train           cross_source
   spec∈S     cross_structure     strict

* cross_structure: unseen composition, lab seen  -> generalise to new CAR species.
* cross_source:    unseen lab, composition seen  -> generalise across labs/instruments.
* strict:          both unseen                    -> the sealed headline.

Mirror clusters (same acquisition reposted across databases) are unioned into the
Union-Find AND, for the source axis, any mirror cluster touching a held-out lab is
removed from fit-train, so an identical spectrum can never sit on both sides.

Non-holdout classes keep the v5 component-based dev/test (so their eval is still
leakage-free). Emits ``grouped_split_v6.json`` (schema version 2, additive: keeps
v1 ``dev``/``test``/``drop_train``/``dev_comp``/``test_comp`` for the cross_structure
axis, adds ``axes`` + ``row_*`` maps + ``holdout_source_labs``).

Usage::

    python scripts/22_build_grouped_v6.py --config configs/v6-cleanCAR.yaml            # audit
    python scripts/22_build_grouped_v6.py --config configs/v6-cleanCAR.yaml --emit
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

from lipnovo.utils import load_config, iter_jsonl                      # noqa: E402

SPLITS = ("train", "val", "test")
HOLDOUT_CLASSES = ("CAR",)

# Labs that are NOT independent experimental laboratories and so may never be a
# held-out "unseen lab" for the cross-source axis (they can still be fit-train):
#   in-silico predictors and the simulation/challenge set.
NON_LAB_SOURCES = frozenset({"msdial", "massspecgym"})
NON_LAB_IDS = frozenset({"msdial", "massspecgym", "riken", "unknown",
                         "mona:unknown", "massbank:unknown", None})
# Riken is the incumbent single source: keep it in fit-train (it carries most CAR
# structural diversity) rather than holding it out, so cross_source truly measures
# generalisation to NEW public labs with structure still seen.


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


def _scan(curated: Path):
    uf = UnionFind()
    rows = []
    for split in SPLITS:
        for idx, rec in enumerate(iter_jsonl(curated / f"{split}.jsonl")):
            sp = _species_node(rec)
            uf.add(sp)
            node = sp
            ik = rec.get("inchikey")
            if ik:
                node = "I|" + ik
                uf.add(node); uf.union(node, sp)
            mc = rec.get("mirror_cluster_id")
            if mc:                                   # acquisition atomicity
                mnode = "M|" + mc
                uf.add(mnode); uf.union(mnode, sp)
            lab = rec.get("label") or {}
            rows.append({
                "split": split, "idx": idx, "node": node,
                "cls": lab.get("lipid_class"),
                "source": rec.get("source"),
                "label_source": rec.get("label_source"),
                "source_lab_id": rec.get("source_lab_id"),
                "provenance_group_id": rec.get("provenance_group_id"),
                "mirror_cluster_id": mc,
            })
    for r in rows:
        r["comp"] = uf.find(r["node"])
    return rows


def _component_table(rows):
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


def _dominant_exp_class(comp) -> str:
    return comp["classes"].most_common(1)[0][0] if comp["classes"] else "?"


def assign_structure(comps, rng, dev_frac, test_frac, car_dev_frac, car_test_frac):
    """Route experimental components to dev/test/fit per dominant class (v5 logic)."""
    role = {}
    exp = [k for k, c in comps.items() if c["n_exp"] > 0]
    by_class = defaultdict(list)
    for k in exp:
        by_class[_dominant_exp_class(comps[k])].append(k)
    for cls, ks in by_class.items():
        ks.sort(key=lambda k: (comps[k]["n_exp"], rng.random()), reverse=True)
        if cls in HOLDOUT_CLASSES:
            df, tf = car_dev_frac, car_test_frac
        else:
            df, tf = dev_frac, test_frac
        ff = max(0.0, 1.0 - df - tf)
        dev_r = test_r = fit_r = 0.0
        for k in ks:
            ne = comps[k]["n_exp"]
            tot = dev_r + test_r + fit_r + ne
            deficit = {"dev": df * tot - dev_r, "test": tf * tot - test_r,
                       "fit": ff * tot - fit_r}
            r = max(deficit, key=lambda kk: (deficit[kk],
                                             1 if (cls in HOLDOUT_CLASSES and kk == "test") else 0))
            role[k] = r
            if r == "dev": dev_r += ne
            elif r == "test": test_r += ne
            else: fit_r += ne
    for k in exp:
        role.setdefault(k, "fit")
    return role


def _eligible_labs(rows):
    """Row-count per real experimental CAR lab (holdout candidates)."""
    cnt = Counter()
    for r in rows:
        if r["cls"] in HOLDOUT_CLASSES and r["split"] in ("val", "test") \
                and r["label_source"] in ("library", "curated") \
                and r["source"] not in NON_LAB_SOURCES \
                and r["source_lab_id"] not in NON_LAB_IDS:
            cnt[r["source_lab_id"]] += 1
    return cnt


def choose_holdout_labs(lab_counts, rng, n_dev=2, n_test=2, min_rows=6):
    """Pick disjoint dev/test held-out labs from well-populated eligible labs."""
    cand = sorted((l for l, c in lab_counts.items() if c >= min_rows),
                  key=lambda l: (lab_counts[l], rng.random()), reverse=True)
    # interleave so dev/test both get sizeable labs
    test_labs, dev_labs = [], []
    for i, l in enumerate(cand[: n_dev + n_test]):
        (test_labs if i % 2 == 0 else dev_labs).append(l)
        if len(test_labs) >= n_test and len(dev_labs) >= n_dev:
            break
    return set(dev_labs), set(test_labs)


def build_axes(rows, comps, struct_role, rng, args):
    """Return per-row axis assignment dicts and holdout metadata.

    A held-out lab is held out across ALL splits: every one of its CAR rows
    (train/val/test origin) becomes cross_source / strict EVAL and is kept out of
    fit-train. cross_structure holds out whole species components (train twins are
    dropped). fit-train CAR = structure seen AND lab seen (any origin).
    """
    lab_counts = _eligible_labs(rows)
    dev_labs, test_labs = choose_holdout_labs(
        lab_counts, rng, args.car_dev_labs, args.car_test_labs, args.min_lab_rows)
    held_labs = dev_labs | test_labs

    def srole(comp):
        return struct_role.get(comp, "fit")

    comp_id, mc_held = {}, set()

    def cid(root):
        return comp_id.setdefault(root, len(comp_id))

    axes = {a: {"dev": {"val": [], "test": [], "train": []},
                "test": {"val": [], "test": [], "train": []}}
            for a in ("cross_structure", "cross_source", "strict")}
    row_group = {a: {"train": {}, "val": {}, "test": {}} for a in axes}
    drop_train = []
    fit_car_new = {"train": [], "val": [], "test": []}   # re-mined CAR kept in fit (treatment)

    for r in rows:
        is_car = r["cls"] in HOLDOUT_CLASSES
        c = r["comp"]; l = r["source_lab_id"]; split = r["split"]
        s_held = srole(c) in ("dev", "test")
        l_held = is_car and l in held_labs

        if not is_car:
            if split == "train":
                if s_held:
                    drop_train.append(r["idx"])
                continue
            if s_held:
                rl = srole(c)
                axes["cross_structure"][rl][split].append(r["idx"])
                row_group["cross_structure"][split][r["idx"]] = cid(c)
            continue

        # --- CAR (any split) ---
        if (s_held or l_held) and r["mirror_cluster_id"]:
            mc_held.add(r["mirror_cluster_id"])

        if l_held and not s_held:                    # cross_source: unseen lab, seen structure
            role = "dev" if l in dev_labs else "test"
            axes["cross_source"][role][split].append(r["idx"])
            row_group["cross_source"][split][r["idx"]] = l
        elif s_held and not l_held:                  # cross_structure: unseen structure, seen lab
            if split == "train":
                drop_train.append(r["idx"])          # leaked twin of a held component
                continue
            role = srole(c)
            axes["cross_structure"][role][split].append(r["idx"])
            row_group["cross_structure"][split][r["idx"]] = cid(c)
        elif s_held and l_held:                      # strict: both unseen (headline)
            role = "dev" if l in dev_labs else "test"
            axes["strict"][role][split].append(r["idx"])
            row_group["strict"][split][r["idx"]] = f"{cid(c)}|{l}"
        else:                                        # fit-train CAR (structure+lab seen)
            if r["source"] in ("massbank", "mona"):
                fit_car_new[split].append(r["idx"])

    # second pass: fit rows sharing a held mirror cluster must also leave fit-train
    mc_exclude = {"train": [], "val": [], "test": []}
    if mc_held:
        in_axis = {s: set() for s in SPLITS}
        for a in axes:
            for role in ("dev", "test"):
                for s in SPLITS:
                    in_axis[s].update(axes[a][role][s])
        drop_set = set(drop_train)
        for r in rows:
            if r["cls"] in HOLDOUT_CLASSES and r["mirror_cluster_id"] in mc_held:
                s, i = r["split"], r["idx"]
                if i not in in_axis[s] and not (s == "train" and i in drop_set):
                    mc_exclude[s].append(i)

    return {
        "axes": axes, "row_group": row_group, "drop_train": drop_train,
        "mc_exclude": mc_exclude, "fit_car_new": fit_car_new,
        "dev_labs": sorted(dev_labs), "test_labs": sorted(test_labs),
        "held_labs": sorted(held_labs), "mc_held": sorted(mc_held),
        "lab_counts": dict(lab_counts.most_common()), "comp_id": comp_id,
    }


def _axis_counts(axes, axis):
    d = sum(len(axes[axis]["dev"][s]) for s in SPLITS)
    t = sum(len(axes[axis]["test"][s]) for s in SPLITS)
    return d, t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--dev-frac", type=float, default=0.20)
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--car-dev-frac", type=float, default=0.30)
    ap.add_argument("--car-test-frac", type=float, default=0.35)
    ap.add_argument("--car-dev-labs", type=int, default=2)
    ap.add_argument("--car-test-labs", type=int, default=3)
    ap.add_argument("--min-lab-rows", type=int, default=6)
    ap.add_argument("--strict-min-rows", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20260701)
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--out", default="data_processed/grouped_split_v6.json")
    args = ap.parse_args()

    cfg = load_config(args.config)
    curated = Path(cfg["data"]["curated_dir"])
    rows = _scan(curated)
    comps = _component_table(rows)
    rng = np.random.default_rng(args.seed)
    struct_role = assign_structure(comps, rng, args.dev_frac, args.test_frac,
                                   args.car_dev_frac, args.car_test_frac)
    res = build_axes(rows, comps, struct_role, rng, args)
    axes = res["axes"]

    print("\n=== v6 GROUPED SPLIT (CAR 2x2 axes) ===")
    print(f"eligible CAR labs (row counts): {res['lab_counts']}")
    print(f"held-out DEV labs:  {res['dev_labs']}")
    print(f"held-out TEST labs: {res['test_labs']}")
    for a in ("cross_structure", "cross_source", "strict"):
        d, t = _axis_counts(axes, a)
        print(f"  {a:16s} DEV={d:4d}  TEST={t:4d}")
    strict_test = sum(len(axes["strict"]["test"][s]) for s in SPLITS)
    gate1 = strict_test >= args.strict_min_rows and len(res["test_labs"]) >= 2
    print(f"GATE 1 (strict TEST >= {args.strict_min_rows} rows, >=2 labs): "
          f"{'PASS' if gate1 else 'UNDERPOWERED — report cross_structure + cross_source only'}")
    n_treat = sum(len(v) for v in res["fit_car_new"].values())
    print(f"fit-train NEW CAR rows (clean-CAR treatment set): {n_treat}")
    print(f"held mirror clusters: {len(res['mc_held'])}  extra fit exclusions: "
          f"{sum(len(v) for v in res['mc_exclude'].values())}")

    if not args.emit:
        print("\n(audit only; pass --emit to write the manifest)")
        return

    cs = axes["cross_structure"]
    payload = {
        "version": 2, "seed": args.seed,
        "n": {s: sum(1 for r in rows if r["split"] == s) for s in SPLITS},
        # v1-compatible keys == cross_structure axis (val/test only, as v5)
        "dev": {s: cs["dev"][s] for s in ("val", "test")},
        "test": {s: cs["test"][s] for s in ("val", "test")},
        "drop_train": res["drop_train"],
        "dev_comp": {s: [res["row_group"]["cross_structure"][s].get(i) for i in cs["dev"][s]]
                     for s in ("val", "test")},
        "test_comp": {s: [res["row_group"]["cross_structure"][s].get(i) for i in cs["test"][s]]
                      for s in ("val", "test")},
        "dev_fold": {s: [1] * len(cs["dev"][s]) for s in ("val", "test")},
        # v6 additions
        "axes": axes,
        "row_group": {a: {s: {str(k): v for k, v in res["row_group"][a][s].items()}
                          for s in SPLITS} for a in axes},
        "mc_exclude": res["mc_exclude"],
        "fit_car_new": res["fit_car_new"],
        "holdout_source_labs": res["held_labs"],
        "holdout_dev_labs": res["dev_labs"],
        "holdout_test_labs": res["test_labs"],
        "held_mirror_clusters": res["mc_held"],
        "lab_counts": res["lab_counts"],
        "gate1_pass": bool(gate1),
    }
    payload["hash"] = hashlib.sha1(
        json.dumps({k: payload[k] for k in ("axes", "drop_train", "fit_car_new")},
                   sort_keys=True, default=str).encode()).hexdigest()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload), encoding="utf-8")
    print(f"\n=== EMITTED {out} (hash {payload['hash'][:12]}) ===")


if __name__ == "__main__":
    main()
