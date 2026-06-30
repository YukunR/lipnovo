"""A4.0 — gold-vs-decoy fragment probe (validate the premise BEFORE training).

Computes, on real gold labels, whether the chain-diagnostic fragment evidence
actually prefers the TRUE chain split over mass-degenerate decoys:

  frag_margin(gold) = frag_score(gold) - max frag_score(chain-split decoys)

Reported per label_source so the in-silico risk is explicit: if in-silico gold
margins are ~0 (synthetic spectra lack realistic FA-loss ions) we gate the A4
signal to experimental/library rows. Pure data analysis (no model / no GPU).

Usage::

    python scripts/11_frag_probe.py --config configs/v4-combo.yaml --split val
    python scripts/11_frag_probe.py --config configs/v4-combo.yaml --split train --sample 8000
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config                  # noqa: E402
from lipnovo.data.vocab import Vocab                    # noqa: E402
from lipnovo.data.targets import parse_tokens           # noqa: E402
from lipnovo.chem.fragment_ions import frag_score, frag_margin  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4-combo.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--sample", type=int, default=0, help="random subset size (0=all)")
    ap.add_argument("--tol-ppm", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    vtok = vocab.tokens
    d = Path(cfg["data"]["processed_dir"]) / args.split
    meta = json.loads((d / "meta.json").read_text())
    adduct_legend = meta["adducts"]
    ls_legend = meta["label_source"]

    mz = np.load(d / "mz.npy", mmap_mode="r")
    inten = np.load(d / "intensity.npy", mmap_mode="r")
    peak_off = np.load(d / "peak_off.npy")
    tokens = np.load(d / "tokens.npy", mmap_mode="r")
    tok_off = np.load(d / "tok_off.npy")
    precursor = np.load(d / "precursor_mz.npy", mmap_mode="r")
    adduct = np.load(d / "adduct.npy", mmap_mode="r")
    label_source = np.load(d / "label_source.npy", mmap_mode="r")
    n = len(peak_off) - 1

    idx = np.arange(n)
    if args.sample and args.sample < n:
        idx = np.random.default_rng(args.seed).choice(n, args.sample, replace=False)

    # per-group accumulators
    agg = defaultdict(lambda: {"n": 0, "applicable": 0, "scored": [],
                               "margins": [], "decoyable": 0,
                               "score_when_decoyable": []})
    for i in idx:
        i = int(i)
        ls = ls_legend[int(label_source[i])]
        g = agg[ls]
        g["n"] += 1
        aid = int(adduct[i])
        if aid == 0:                              # unknown adduct -> can't place fragments
            continue
        add = adduct_legend[aid]
        toks = [vtok[int(t)] for t in tokens[tok_off[i]:tok_off[i + 1]]]
        comp = parse_tokens(toks)
        p0, p1 = int(peak_off[i]), int(peak_off[i + 1])
        pmz = np.array(mz[p0:p1], dtype=np.float64)
        pint = np.array(inten[p0:p1], dtype=np.float64)
        prec = float(precursor[i])
        s = frag_score(comp, pmz, pint, prec, add, tol_ppm=args.tol_ppm)
        if s is None:
            continue
        g["applicable"] += 1
        g["scored"].append(s)
        m = frag_margin(comp, pmz, pint, prec, add, tol_ppm=args.tol_ppm)
        if m is not None:
            g["decoyable"] += 1
            g["margins"].append(m)
            g["score_when_decoyable"].append(s)

    print(f"\nfragment probe  split={args.split}  n={len(idx)}  tol={args.tol_ppm}ppm")
    print(f"{'group':<12}{'n':>7}{'applic%':>9}{'gold_score':>11}"
          f"{'decoyable':>10}{'margin>0%':>10}{'margin>=.05%':>13}{'mean_margin':>12}"
          f"{'ev>0:win%':>11}")
    for ls in sorted(agg):
        g = agg[ls]
        if not g["n"]:
            continue
        sc = np.array(g["scored"]) if g["scored"] else np.array([0.0])
        mg = np.array(g["margins"]) if g["margins"] else np.array([])
        sg = np.array(g["score_when_decoyable"]) if g["score_when_decoyable"] else np.array([])
        applic = g["applicable"] / max(g["n"], 1)
        pos = float((mg > 0).mean()) if mg.size else float("nan")
        sep = float((mg >= 0.05).mean()) if mg.size else float("nan")
        mm = float(mg.mean()) if mg.size else float("nan")
        # discriminative power CONDITIONED on chain evidence actually existing:
        ev = sg > 0
        win = float((mg[ev] > 0).mean()) if ev.any() else float("nan")
        print(f"{ls:<12}{g['n']:>7}{applic*100:>8.1f}%{sc.mean():>11.3f}"
              f"{g['decoyable']:>10}{pos*100:>9.1f}%{sep*100:>12.1f}%{mm:>12.3f}"
              f"{win*100:>10.1f}%")


if __name__ == "__main__":
    main()
