"""B5 — evaluate the trained co-attending model on the held-out dual-mode set.

For each of the ~359 purely-experimental dual-mode molecules (from fusion_eval.json),
build a 2-slot batch (one pos + one neg spectrum) and decode with the PRIMARY fused
path (`decode_fused`); also decode each slot alone (`decode_batch`, adduct known) for
the pos-only / neg-only baselines. Report molecule-level species/molecular accuracy
fused vs single.

Single-mode full-val regression is checked separately by `03_evaluate.py`.

Usage:  python scripts/07_eval_pairs.py --config configs/phaseB.yaml --ckpt runs/phaseB/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config                                   # noqa: E402
from lipnovo.data.vocab import Vocab                                    # noqa: E402
from lipnovo.data.targets import parse_tokens                          # noqa: E402
from lipnovo.data.dataset import LipidSpectraDataset, collate, collate_pairs, _SLOT_KEYS  # noqa: E402
from lipnovo.model.lipnovo_model import build_model                    # noqa: E402
from lipnovo.model.grammar import GrammarMasks, load_class_chaincount  # noqa: E402
from lipnovo.chem.lipid_mass import CompositionMassModel               # noqa: E402
from lipnovo.decode import decode_fused, decode_batch                  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phaseB.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-mols", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))
    meta = json.loads((proc / "val" / "meta.json").read_text())
    model = build_model(cfg, len(vocab), vocab.pad_id,
                        len(meta["adducts"]), len(meta["polarity"])).to(device)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if missing or unexpected:
        print(f"[load] missing={list(missing)} unexpected={list(unexpected)}")
    model.eval()

    fusion_eval = json.loads((proc / "fusion_eval.json").read_text())
    legend = meta["adducts"]
    counts = {m: [0, 0] for m in ("pos", "neg", "fused")}
    n = 0

    def acc(toks, gold_toks):
        p, g = parse_tokens(toks), parse_tokens(gold_toks)
        return int(p.species_key() == g.species_key()), int(p.molecular_key() == g.molecular_key())

    for split, mols in fusion_eval.items():
        ds = LipidSpectraDataset(proc / split, vocab, augment=None,
                                 max_tokens=cfg["data"]["max_tokens"])
        if args.max_mols:
            mols = mols[:args.max_mols]
        for m in mols:
            pos_it = ds[int(m["pos_idx"][0])]
            neg_it = ds[int(m["neg_idx"][0])]
            gold = [vocab.tokens[i] for i in ds[int(m["target_idx"])]["target"].tolist()
                    if i != vocab.pad_id]
            # fused (2 slots)
            paired = [{"slots": [{k: pos_it[k] for k in _SLOT_KEYS},
                                 {k: neg_it[k] for k in _SLOT_KEYS}],
                       **{k: pos_it[k] for k in ("dec_in", "target", "roles",
                                                 "neutral_mass", "class_id", "label_source", "index")}}]
            fb = {k: v.to(device) for k, v in collate_pairs(paired, vocab.pad_id, 2).items()}
            fres = decode_fused(model, fb, vocab, masks, cfg, mass_model, legend, device=device)[0]
            # single-mode baselines (adduct known)
            sb = {k: v.to(device) for k, v in collate([pos_it, neg_it], vocab.pad_id).items()}
            sres = decode_batch(model, sb, vocab, masks, cfg, mass_model, legend,
                                meta["polarity"], device=device, adduct_known=True)
            sp, mol = acc(fres["tokens"], gold)
            counts["fused"][0] += sp; counts["fused"][1] += mol
            for tag, r in (("pos", sres[0]), ("neg", sres[1])):
                sp, mol = acc(r["tokens"], gold)
                counts[tag][0] += sp; counts[tag][1] += mol
            n += 1

    print(f"\nHeld-out dual-mode eval (molecule-level, n={n})")
    print(f"  {'mode':<8}{'species':>10}{'molecular':>11}")
    for tag in ("pos", "neg", "fused"):
        print(f"  {tag:<8}{counts[tag][0]/max(n,1):>10.3f}{counts[tag][1]/max(n,1):>11.3f}")


if __name__ == "__main__":
    main()
