"""B0 — decode-time late fusion of positive+negative spectra (NO training).

Measures the *ceiling* of combining the two ion modes before investing in the full
co-attending encoder (Phase B1-B5). For each molecule that was measured in both
polarities, we decode each spectrum independently with the current single-mode
model, then merge the two candidate sets by consensus (sum of per-mode normalised
log-probs) + precursor-mass agreement, and compare the fused top-1 against each
single mode alone.

Reuses the real inference path (`decode.decode_batch`, adduct inferred) and the
real preprocessing transforms (`preprocess._select_peaks`, ADDUCTS/POLARITY
legends) so inputs match training exactly.

Paired set: molecules grouped by InChIKey connectivity block (first 14 chars; safe
because targets encode only composition, not stereo/sn). val+test pooled. Reported
at both molecule-level and spectrum-pair level. NOTE: using test here is a capability
ceiling measurement, not model selection.

Usage::

    python scripts/06_eval_fusion.py --config configs/arch-v2-phaseA2.yaml \
        --ckpt runs/arch-v2-phaseA2/best.pt --splits val test
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config, iter_jsonl                       # noqa: E402
from lipnovo.data.vocab import Vocab                                    # noqa: E402
from lipnovo.data.targets import parse_tokens                          # noqa: E402
from lipnovo.data.preprocess import _select_peaks, ADDUCTS, POLARITY   # noqa: E402
from lipnovo.model.lipnovo_model import build_model                    # noqa: E402
from lipnovo.model.grammar import GrammarMasks, load_class_chaincount  # noqa: E402
from lipnovo.chem.lipid_mass import CompositionMassModel               # noqa: E402
from lipnovo.decode import decode_batch                                # noqa: E402

ADDUCT_IDX = {a: i for i, a in enumerate(ADDUCTS)}
POL_IDX = {p: i for i, p in enumerate(POLARITY)}


# --------------------------------------------------------------------------- #
# build model inputs directly from raw jsonl (mirrors preprocess.py)
# --------------------------------------------------------------------------- #
def rec_to_spec(rec: dict, max_peaks: int) -> dict | None:
    tt = (rec.get("label") or {}).get("target_tokens") or []
    if not tt:
        return None
    mz, it = _select_peaks(rec.get("mz") or [],
                           rec.get("normalized_intensity") or rec.get("intensity") or [],
                           max_peaks)
    if mz.size == 0:
        return None
    col = rec.get("collision") or {}
    return {
        "mz": mz, "intensity": it,
        "precursor_mz": float(rec["precursor_mz"]) if rec.get("precursor_mz") is not None else float("nan"),
        "adduct": ADDUCT_IDX.get(rec.get("adduct"), 0),
        "polarity": POL_IDX.get(rec.get("polarity") or "unknown", 0),
        "ce": float(col["energy"]) if col.get("energy") is not None else float("nan"),
        "rt": float(rec["rt_normalized"]) if rec.get("rt_normalized") is not None else float("nan"),
        "gold": tt, "n_chains": len(parse_tokens(tt).chains),
    }


def collate_specs(specs: list[dict], device) -> dict:
    B = len(specs)
    max_p = max(max(s["mz"].size for s in specs), 1)
    mz = torch.zeros(B, max_p); it = torch.zeros(B, max_p)
    pm = torch.ones(B, max_p, dtype=torch.bool)
    for j, s in enumerate(specs):
        p = s["mz"].size
        mz[j, :p] = torch.from_numpy(s["mz"]); it[j, :p] = torch.from_numpy(s["intensity"])
        pm[j, :p] = False
    t = lambda k, dt: torch.tensor([s[k] for s in specs], dtype=dt)  # noqa: E731
    return {
        "mz": mz.to(device), "intensity": it.to(device), "peak_mask": pm.to(device),
        "precursor_mz": t("precursor_mz", torch.float32).to(device),
        "adduct": t("adduct", torch.long).to(device),
        "polarity": t("polarity", torch.long).to(device),
        "ce": t("ce", torch.float32).to(device), "rt": t("rt", torch.float32).to(device),
    }


def decode_all(model, specs, vocab, masks, cfg, mass_model, meta, device, bs=128):
    """Decode every spectrum; return list of result dicts (with 'candidates')."""
    out = []
    for i in range(0, len(specs), bs):
        batch = collate_specs(specs[i:i + bs], device)
        res = decode_batch(model, batch, vocab, masks, cfg, mass_model,
                           meta["adducts"], meta["polarity"], device=device,
                           enforce_sum=True, adduct_known=False)
        out.extend(res)
    return out


# --------------------------------------------------------------------------- #
# fusion of two candidate sets
# --------------------------------------------------------------------------- #
def _cand_map(res, floor_margin=2.0):
    """seq(tuple) -> best logprob_norm for that sequence; plus a floor for absent."""
    m = {}
    for c in res["candidates"]:
        key = tuple(c["tokens"])
        lp = c["logprob_norm"]
        if key not in m or lp > m[key][0]:
            m[key] = (lp, c.get("mass_ok", False))
    floor = (min(v[0] for v in m.values()) - floor_margin) if m else -1e9
    return m, floor


def fuse(res_pos, res_neg, mass_bonus=0.5):
    """Merge two candidate sets: score = lp_pos + lp_neg (+bonus if both mass_ok)."""
    mp, fp = _cand_map(res_pos)
    mn, fn = _cand_map(res_neg)
    keys = set(mp) | set(mn)
    best, best_score = None, -1e30
    for k in keys:
        lpp, okp = mp.get(k, (fp, False))
        lpn, okn = mn.get(k, (fn, False))
        score = lpp + lpn + (mass_bonus if (okp and okn) else 0.0)
        if score > best_score:
            best_score, best = score, k
    return list(best) if best else res_pos["candidates"][0]["tokens"]


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/arch-v2-phaseA2.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-mols", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    meta = json.loads((proc / "val" / "meta.json").read_text())
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"])
    model = build_model(cfg, len(vocab), vocab.pad_id,
                        len(meta["adducts"]), len(meta["polarity"])).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"]); model.eval()
    max_peaks = cfg["data"]["max_peaks"]

    # group by connectivity block across the chosen splits
    groups: dict[str, dict] = defaultdict(lambda: {"pos": [], "neg": [], "gold": None})
    curated = Path(cfg["data"]["curated_dir"])
    for split in args.splits:
        for rec in iter_jsonl(curated / f"{split}.jsonl"):
            ik = rec.get("inchikey"); pol = rec.get("polarity")
            if not ik or pol not in ("positive", "negative"):
                continue
            s = rec_to_spec(rec, max_peaks)
            if s is None:
                continue
            g = groups[ik[:14]]
            g["pos" if pol == "positive" else "neg"].append(s)
    # pick most-resolved gold per group
    both = {k: g for k, g in groups.items() if g["pos"] and g["neg"]}
    if args.max_mols:
        both = dict(list(both.items())[:args.max_mols])
    for g in both.values():
        allspec = g["pos"] + g["neg"]
        g["gold"] = max(allspec, key=lambda s: (s["n_chains"], len(s["gold"])))["gold"]

    n_pairs = sum(min(len(g["pos"]), len(g["neg"])) for g in both.values())
    print(f"Paired molecules (connectivity block): {len(both)} | "
          f"min cross-mode pairs: {n_pairs}")

    # decode every unique spectrum once
    allspecs, idx = [], {}
    for k, g in both.items():
        for tag in ("pos", "neg"):
            for j, s in enumerate(g[tag]):
                idx[(k, tag, j)] = len(allspecs); allspecs.append(s)
    print(f"Decoding {len(allspecs)} spectra ...")
    results = decode_all(model, allspecs, vocab, masks, cfg, mass_model, meta, device)

    def acc(pred_toks, gold_toks):
        p, g = parse_tokens(pred_toks), parse_tokens(gold_toks)
        return (p.species_key() == g.species_key(),
                p.molecular_key() == g.molecular_key())

    # ---- molecule-level: best pos spectrum, best neg spectrum, fused of the two
    counts = {m: {"pos": [0, 0], "neg": [0, 0], "fused": [0, 0]} for m in ("mol",)}
    pair_counts = {"pos": [0, 0], "neg": [0, 0], "fused": [0, 0]}
    n_mol = 0; n_pair = 0
    for k, g in both.items():
        gold = g["gold"]
        pos_res = [results[idx[(k, "pos", j)]] for j in range(len(g["pos"]))]
        neg_res = [results[idx[(k, "neg", j)]] for j in range(len(g["neg"]))]
        # molecule-level: take the single highest-rerank spectrum per mode
        bp = max(pos_res, key=lambda r: r["rerank"])
        bn = max(neg_res, key=lambda r: r["rerank"])
        fused = fuse(bp, bn)
        n_mol += 1
        for tag, toks in (("pos", bp["tokens"]), ("neg", bn["tokens"]), ("fused", fused)):
            sp, mol = acc(toks, gold)
            counts["mol"][tag][0] += sp; counts["mol"][tag][1] += mol
        # spectrum-pair level: every pos x neg combination
        for rp in pos_res:
            for rn in neg_res:
                n_pair += 1
                f = fuse(rp, rn)
                for tag, toks in (("pos", rp["tokens"]), ("neg", rn["tokens"]), ("fused", f)):
                    sp, mol = acc(toks, gold)
                    pair_counts[tag][0] += sp; pair_counts[tag][1] += mol

    def show(title, c, n):
        print(f"\n{title} (n={n})")
        print(f"  {'mode':<8}{'species':>10}{'molecular':>11}")
        for tag in ("pos", "neg", "fused"):
            print(f"  {tag:<8}{c[tag][0]/max(n,1):>10.3f}{c[tag][1]/max(n,1):>11.3f}")

    show("MOLECULE-LEVEL", counts["mol"], n_mol)
    show("SPECTRUM-PAIR-LEVEL", pair_counts, n_pair)


if __name__ == "__main__":
    main()
