"""D3.0 — build a class-diagnostic-ion table by MINING experimental spectra, then
probe whether those ions discriminate the lipid CLASS (the cascade root).

The curated weakness is a CLASS problem: on `curated/sp-novel` (the honest, leakage
-free cohort) class collapses to ~0.63 vs 0.97 elsewhere, and a wrong class forces a
mass-consistent wrong species via the A1 cascade. Headgroup signature ions (PC/SM
->184.073, PE neutral-loss 141, PI->241.01, ...) pin class straight from the spectrum.
Rather than hardcode lipidomics m/z (calibration / convention risk), we MINE the most
class-discriminative product-ion m/z and precursor neutral-losses from the EXPERIMENTAL
train rows (label_source in library/curated/standard; in-silico excluded so synthetic
artifacts don't seed the table), score each feature by frequency-in-class * specificity
-vs-other-classes, and keep the top-K per (class, polarity).

Then PROBE on a held-out split (default val): per label_source report
  - coverage   = % rows whose GOLD class has >=1 of its diagnostic ions present,
  - ion-argmax = % rows where scoring all classes' ion sets picks the gold class
                 (class identification by ions ALONE — the premise),
and a per-class coverage table on `curated/sp-novel` (do the ions cover the FAILING
classes?) plus the in_silico coverage (does the feature get training signal, or must
D3.2 gate to experimental rows — the A4.0 in-silico question).

Gate D3.1/D3.2 on this: proceed only if ions discriminate class with usable coverage
on curated/sp-novel.

Usage::

    python scripts/12_build_diag_ions.py --config configs/v4-combo.yaml
    python scripts/12_build_diag_ions.py --config configs/v4-combo.yaml --eval-split val --no-write
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config                  # noqa: E402
from lipnovo.data.vocab import Vocab                    # noqa: E402
from lipnovo.leakage import load_novel_manifest         # noqa: E402

MINE_SOURCES = {"library", "curated", "standard"}       # experimental only (no in-silico)
BIN = 0.01              # Da resolution; features are INTEGER bin indices (robust, no float eq)
TOL_BINS = 2            # +/- bins of tolerance (+/-0.02 Da) absorbing library calibration scatter
NL_MIN, NL_MAX = 0.5, 360.0
MIN_INT = 0.02          # peak intensity floor (base-peak-normalised) to count a feature


def _load_shard(d: Path):
    return {
        "mz": np.load(d / "mz.npy", mmap_mode="r"),
        "inten": np.load(d / "intensity.npy", mmap_mode="r"),
        "peak_off": np.load(d / "peak_off.npy"),
        "precursor": np.load(d / "precursor_mz.npy", mmap_mode="r"),
        "class_id": np.load(d / "class_id.npy", mmap_mode="r"),
        "polarity": np.load(d / "polarity.npy", mmap_mode="r"),
        "label_source": np.load(d / "label_source.npy", mmap_mode="r"),
        # class_id indexes THIS shard's own legend (order differs across splits!)
        "classes": json.loads((d / "meta.json").read_text())["classes"],
    }


def _row_features(sh, i: int) -> set:
    """Set of (kind, ibin) features present in spectrum i (intensity-gated).

    Each kept peak is expanded to its bin +/- TOL_BINS neighbours so that the
    +/-0.02 Da library calibration scatter does not split one ion across bins
    (mining frequency and matching both use this SAME tolerant set)."""
    p0, p1 = int(sh["peak_off"][i]), int(sh["peak_off"][i + 1])
    pmz = np.asarray(sh["mz"][p0:p1], dtype=np.float64)
    pint = np.asarray(sh["inten"][p0:p1], dtype=np.float64)
    pmz = pmz[pint >= MIN_INT]
    feats = set()
    for v in pmz:
        b = int(round(v / BIN))
        for db in range(-TOL_BINS, TOL_BINS + 1):
            feats.add(("ion", b + db))
    prec = float(sh["precursor"][i])
    if np.isfinite(prec):
        for v in pmz:
            nl = prec - v
            if NL_MIN < nl < NL_MAX:
                b = int(round(nl / BIN))
                for db in range(-TOL_BINS, TOL_BINS + 1):
                    feats.add(("nl", b + db))
    return feats


def build_table(shards, pol_legend, ls_legend, args):
    """Mine class-discriminative ion/NL features from experimental fit-train rows.

    ``shards`` is a list of ``(shard_dir, fit_mask_or_None)``; when a fit-mask is
    given only rows with ``mask[i]`` are mined (used to exclude grouped DEV/TEST
    rows + leaked train twins → no feature-level leakage).
    """
    # (pol, class) -> {feature: present_count} ; (pol) -> #spectra per class
    feat_in = defaultdict(lambda: defaultdict(int))
    n_spec = defaultdict(int)               # (pol, class) -> n spectra
    feat_pol = defaultdict(lambda: defaultdict(int))   # pol -> {feature: count over ALL classes}
    n_pol = defaultdict(int)                # pol -> n spectra (all classes)
    n_mined = 0

    for shard_dir, fit_mask in shards:
        sh = _load_shard(shard_dir)
        classes = sh["classes"]
        n = len(sh["peak_off"]) - 1
        idx = np.arange(n)
        if fit_mask is not None:
            idx = idx[fit_mask[:n]]
        if args.sample and args.sample < len(idx):
            idx = np.random.default_rng(args.seed).choice(idx, args.sample, replace=False)
        for i in idx:
            i = int(i)
            if ls_legend[int(sh["label_source"][i])] not in MINE_SOURCES:
                continue
            pol = pol_legend[int(sh["polarity"][i])]
            if pol == "unknown":
                continue
            cls = classes[int(sh["class_id"][i])]
            feats = _row_features(sh, i)
            if not feats:
                continue
            n_mined += 1
            n_spec[(pol, cls)] += 1
            n_pol[pol] += 1
            for f in feats:
                feat_in[(pol, cls)][f] += 1
                feat_pol[pol][f] += 1

    table = {}                              # class -> polarity -> [feature dicts]
    for (pol, cls), counts in feat_in.items():
        nc = n_spec[(pol, cls)]
        if nc < args.min_class_spec:
            continue
        npol = n_pol[pol]
        scored = []
        for f, cin in counts.items():
            freq = cin / nc                                 # P(feature | class,pol)
            out = feat_pol[pol][f] - cin                    # present in OTHER classes
            n_out = npol - nc
            freq_out = out / max(n_out, 1)                  # P(feature | other,pol)
            spec = freq / (freq + freq_out + 1e-9)          # specificity to this class
            if freq < args.min_freq or spec < args.min_spec:
                continue
            scored.append((freq * spec, f, freq, freq_out, spec))
        scored.sort(reverse=True)
        if not scored:
            continue
        # dedup near-duplicate bins of the same kind (one ion -> one entry)
        kept = []
        for sc in scored:
            _, f, fr, fo, sp = sc
            if any(f[0] == g[1][0] and abs(f[1] - g[1][1]) <= TOL_BINS for g in kept):
                continue
            kept.append(sc)
            if len(kept) >= args.top_k:
                break
        table.setdefault(cls, {})[pol] = [
            {"kind": f[0], "ibin": f[1], "value": round(f[1] * BIN, 4),
             "freq": round(fr, 3), "freq_out": round(fo, 3), "spec": round(sp, 3)}
            for _, f, fr, fo, sp in kept]
    return table, n_mined


def _score_classes(feats: set, table: dict, pol: str):
    """For each class with a feature set in this polarity, count matched features.
    `feats` is already tolerance-expanded, so plain (kind, ibin) membership matches."""
    hits = {}
    for cls, byp in table.items():
        ions = byp.get(pol)
        if not ions:
            continue
        hits[cls] = sum(1 for ent in ions if (ent["kind"], ent["ibin"]) in feats)
    return hits


def probe(val_dir: Path, table: dict, pol_legend, ls_legend,
          sp_novel_rows, sample=0, seed=0):
    sh = _load_shard(val_dir)
    classes = sh["classes"]
    n = len(sh["peak_off"]) - 1
    rows = np.arange(n)
    if sample and sample < n:
        rows = np.random.default_rng(seed).choice(n, sample, replace=False)
    novel = set(int(x) for x in sp_novel_rows) if sp_novel_rows is not None else set()

    agg = defaultdict(lambda: {"n": 0, "scored": 0, "cover": 0, "argmax": 0,
                               "gold_hits": []})
    # per-class coverage on curated/sp-novel
    novel_cov = defaultdict(lambda: {"n": 0, "cover": 0})
    for i in rows:
        i = int(i)
        ls = ls_legend[int(sh["label_source"][i])]
        pol = pol_legend[int(sh["polarity"][i])]
        cls = classes[int(sh["class_id"][i])]
        g = agg[ls]
        g["n"] += 1
        if pol == "unknown" or cls not in table or pol not in table.get(cls, {}):
            continue
        feats = _row_features(sh, i)
        hits = _score_classes(feats, table, pol)
        if cls not in hits:
            continue
        g["scored"] += 1
        gh = hits[cls]
        g["gold_hits"].append(gh)
        cover = gh >= 1
        g["cover"] += int(cover)
        best = max(hits.values())
        winners = [c for c, h in hits.items() if h == best]
        g["argmax"] += int(best >= 1 and len(winners) == 1 and winners[0] == cls)
        if ls == "curated" and i in novel:
            nc = novel_cov[cls]
            nc["n"] += 1
            nc["cover"] += int(cover)

    print(f"\nclass-diagnostic-ion PROBE  split-rows={n}  bin={BIN}Da tol=+/-{TOL_BINS*BIN}Da")
    print(f"{'group':<12}{'n':>7}{'scored%':>9}{'cover%':>9}{'ion_argmax%':>13}"
          f"{'mean_hits':>11}")
    for ls in sorted(agg):
        g = agg[ls]
        if not g["n"]:
            continue
        sc = g["scored"]
        gh = np.array(g["gold_hits"]) if g["gold_hits"] else np.array([0.0])
        print(f"{ls:<12}{g['n']:>7}{sc/max(g['n'],1)*100:>8.1f}%"
              f"{g['cover']/max(sc,1)*100:>8.1f}%{g['argmax']/max(sc,1)*100:>12.1f}%"
              f"{gh.mean():>11.2f}")

    if novel_cov:
        print("\nper-class coverage on curated/sp-novel (the FAILING cohort):")
        print(f"{'class':<10}{'n':>6}{'in_table':>10}{'cover%':>9}")
        for cls in sorted(novel_cov, key=lambda c: -novel_cov[c]["n"]):
            nc = novel_cov[cls]
            intab = "yes" if cls in table else "NO"
            print(f"{cls:<10}{nc['n']:>6}{intab:>10}"
                  f"{nc['cover']/max(nc['n'],1)*100:>8.1f}%")
        # classes present in curated/sp-novel but with NO mined table entry at all
        missing = set()
        sh2 = sh
        for i in (novel if novel else []):
            if ls_legend[int(sh2["label_source"][i])] == "curated":
                c = classes[int(sh2["class_id"][i])]
                if c not in table:
                    missing.add(c)
        if missing:
            print(f"  classes with NO table entry: {sorted(missing)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4-combo.yaml")
    ap.add_argument("--eval-split", default="val")
    ap.add_argument("--sample", type=int, default=0,
                    help="random subset of TRAIN rows to mine (0=all; experimental rows are few)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--top-k", type=int, default=6, help="diagnostic features kept per class/polarity")
    ap.add_argument("--min-freq", type=float, default=0.30,
                    help="min P(feature|class) to keep a feature")
    ap.add_argument("--min-spec", type=float, default=0.70,
                    help="min specificity freq/(freq+freq_out) to keep a feature")
    ap.add_argument("--min-class-spec", type=int, default=30,
                    help="min experimental spectra for a (class,polarity) to mine it")
    ap.add_argument("--no-write", action="store_true", help="probe only, do not write the table")
    ap.add_argument("--grouped-split", default=None,
                    help="path to grouped_split.json; mine only fit-train rows (exclude DEV/TEST + leaked twins)")
    ap.add_argument("--out", default=None,
                    help="output path (default: <class_mass dir>/class_diagnostic_ions.json; "
                         "use a v5-specific path to avoid overwriting the v4 table)")
    ap.add_argument("--eval-sample", type=int, default=0,
                    help="subsample eval-split rows for the probe (0=all; use for the train/in-silico gate)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    proc = Path(cfg["data"]["processed_dir"])
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    meta = json.loads((proc / "train" / "meta.json").read_text())
    pol_legend = meta["polarity"]            # fixed legend (same across splits)
    ls_legend = meta["label_source"]         # fixed legend (same across splits)

    # Assemble the fit-train mining shards. With a grouped split we mine train
    # (minus leaked twins) PLUS the fit-role experimental val/test rows; without
    # one we fall back to the legacy train-only mining.
    import numpy as _np
    from lipnovo.grouped_split import load_grouped_split, fit_train_mask
    shards = []
    gsplit = load_grouped_split(args.grouped_split) if args.grouped_split else None
    if gsplit is not None:
        for sp in ("train", "val", "test"):
            d = proc / sp
            if not d.exists():
                continue
            n = len(_np.load(d / "peak_off.npy")) - 1
            shards.append((d, fit_train_mask(gsplit, sp, n)))
        print(f"mining diagnostic ions from FIT-TRAIN rows of "
              f"{[s[0].name for s in shards]} (grouped split {Path(args.grouped_split).name})")
    else:
        shards = [(proc / "train", None)]
        print(f"mining diagnostic ions from {proc/'train'} (experimental rows only, no grouped split)")

    table, n_mined = build_table(shards, pol_legend, ls_legend, args)
    n_entries = sum(len(b) for b in table.values())
    print(f"mined {n_mined} experimental spectra; "
          f"{len(table)} classes, {n_entries} (class,polarity) entries")

    out = {"classes": table,
           "params": {"bin": BIN, "tol_bins": TOL_BINS, "min_int": MIN_INT,
                      "nl_min": NL_MIN, "nl_max": NL_MAX, "top_k": args.top_k,
                      "min_freq": args.min_freq, "min_spec": args.min_spec,
                      "grouped_split": (gsplit.get("hash") if gsplit else None)}}
    out["hash"] = hashlib.sha1(
        json.dumps(out["classes"], sort_keys=True).encode()).hexdigest()
    if not args.no_write:
        out_path = (Path(args.out) if args.out
                    else Path(cfg["data"]["class_mass_path"]).parent / "class_diagnostic_ions.json")
        out_path.write_text(json.dumps(out, indent=0), encoding="utf-8")
        print(f"wrote {out_path}  (table hash {out['hash'][:12]})")

    m = load_novel_manifest(proc, args.eval_split, vocab=vocab, check=False)
    sp_novel = m.get("sp_novel_rows") if m else None
    if sp_novel is None:
        print("(no novel manifest; per-class sp-novel coverage skipped)")
    probe(proc / args.eval_split, table, pol_legend, ls_legend, sp_novel,
          sample=args.eval_sample, seed=args.seed)


if __name__ == "__main__":
    main()
