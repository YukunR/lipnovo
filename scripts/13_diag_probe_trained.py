"""D3.2 post-hoc diagnostics on the trained v4-diag checkpoint.

Answers three questions:
  (1) GATE FIRING: how large is the DiagIonFingerprint vector added to the
      precursor token, relative to that token's own magnitude, on real curated
      spectra? (Did the zero-init gate actually open and contribute signal?)
  (2) PER-CLASS gain: on curated/sp-novel, class accuracy per gold class with
      the feature ON vs OFF -> which classes the diagnostic ions actually moved.
  (3) ABLATION: zero diag_fp.proj at inference -> if curated/sp-novel class
      falls back toward the v4-combo base, the feature *causes* the gain (not
      just extra training steps).

Usage:
  python scripts/13_diag_probe_trained.py --ckpt runs/v4-diag/step_36000.pt \
      --config configs/v4-diag.yaml
"""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config
from lipnovo.data.vocab import Vocab
from lipnovo.data.dataset import LipidSpectraDataset, collate
from lipnovo.data.targets import parse_tokens
from lipnovo.model.lipnovo_model import build_model
from lipnovo.model.grammar import GrammarMasks, load_class_chaincount
from lipnovo.chem.lipid_mass import CompositionMassModel
from lipnovo.decode import decode_batch
from lipnovo.leakage import load_seen_sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="configs/v4-diag.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg["decode"]["mass_constrain_sum"] = True
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    meta = json.loads((proc / args.split / "meta.json").read_text())
    adduct_legend = meta["adducts"]; ls_legend = meta["label_source"]
    polarity_legend = meta["polarity"]
    ls_idx = {n: i for i, n in enumerate(ls_legend)}

    model = build_model(cfg, len(vocab), vocab.pad_id,
                        len(meta["adducts"]), len(meta["polarity"])).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"]); model.eval()
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))
    seen_sets = load_seen_sets(proc / "train")
    sp_seen, _ = seen_sets

    ds = LipidSpectraDataset(proc / args.split, vocab, augment=None,
                             max_tokens=cfg["data"]["max_tokens"])
    cur_id = ls_idx.get("curated")
    cur_rows = [i for i in range(ds.n) if int(ds.label_source[i]) == cur_id]
    sub = Subset(ds, cur_rows)
    loader = DataLoader(sub, batch_size=cfg["train"]["batch_size"], shuffle=False,
                        num_workers=2, collate_fn=partial(collate, pad_id=vocab.pad_id))

    enc = model.encoder
    diag = enc.diag_fp

    # ---- (1) gate firing magnitude on curated/sp-novel spectra ----
    fire_rel, fire_nz, fire_n = [], 0, 0
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            prec = torch.nan_to_num(batch["precursor_mz"], nan=0.0)
            cond = enc._cond_tokens(batch)                 # (B,3,d)
            fp = diag(batch["mz"], batch["intensity"], batch["peak_mask"],
                      prec, batch["polarity"])             # (B,d)
            prec_tok = cond[:, 0]                          # (B,d)
            # restrict to sp-novel rows
            tgt = batch["target"].cpu().tolist()
            for j in range(len(tgt)):
                gold = parse_tokens([vocab.tokens[i] for i in tgt[j]
                                     if i != vocab.pad_id])
                if repr(gold.species_key()) in sp_seen:
                    continue
                fn = fp[j].norm().item(); pn = prec_tok[j].norm().item()
                fire_rel.append(fn / max(pn, 1e-6))
                fire_n += 1
                if fn > 1e-6:
                    fire_nz += 1
    fire_rel = np.array(fire_rel)
    print("=== (1) GATE FIRING on curated/sp-novel (n=%d) ===" % fire_n)
    print(f"  fraction of rows where fingerprint is non-zero: {fire_nz/max(fire_n,1):.3f}")
    print(f"  ||fp|| / ||precursor_token||  mean={fire_rel.mean():.4f} "
          f"median={np.median(fire_rel):.4f} p90={np.percentile(fire_rel,90):.4f} "
          f"max={fire_rel.max():.4f}")

    # ---- (2)+(3) per-class class-accuracy, feature ON vs OFF (ablation) ----
    def decode_curated(zero_feature: bool):
        if zero_feature:
            saved_w = diag.proj.weight.data.clone()
            saved_b = diag.proj.bias.data.clone()
            diag.proj.weight.data.zero_(); diag.proj.bias.data.zero_()
        # per gold class on sp-novel: [n, class_correct]
        per_cls = defaultdict(lambda: [0, 0])
        tot = [0, 0]
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                results = decode_batch(model, batch, vocab, masks, cfg, mass_model,
                                       adduct_legend, polarity_legend, device=device,
                                       enforce_sum=True, adduct_known=False)
                tgt = batch["target"].cpu().tolist()
                for j, res in enumerate(results):
                    gold = parse_tokens([vocab.tokens[i] for i in tgt[j]
                                         if i != vocab.pad_id])
                    if repr(gold.species_key()) in sp_seen:
                        continue
                    pred = res["comp"]
                    ok = int(pred is not None and pred.lipid_class is not None
                             and pred.lipid_class == gold.lipid_class)
                    gc = gold.lipid_class or "?"
                    per_cls[gc][0] += 1; per_cls[gc][1] += ok
                    tot[0] += 1; tot[1] += ok
        if zero_feature:
            diag.proj.weight.data.copy_(saved_w); diag.proj.bias.data.copy_(saved_b)
        return per_cls, tot

    on_cls, on_tot = decode_curated(False)
    off_cls, off_tot = decode_curated(True)
    print("\n=== (2)+(3) curated/sp-novel CLASS acc, feature ON vs OFF(ablate) ===")
    print(f"  {'class':<10}{'n':>5}{'ON':>8}{'OFF':>8}{'delta':>8}")
    for gc in sorted(on_cls, key=lambda c: -on_cls[c][0]):
        n = on_cls[gc][0]
        on = on_cls[gc][1] / n
        offn = off_cls.get(gc, [n, 0])[0]
        off = off_cls.get(gc, [n, 0])[1] / max(offn, 1)
        print(f"  {gc:<10}{n:>5}{on:>8.3f}{off:>8.3f}{on-off:>+8.3f}")
    print(f"  {'TOTAL':<10}{on_tot[0]:>5}{on_tot[1]/on_tot[0]:>8.3f}"
          f"{off_tot[1]/off_tot[0]:>8.3f}{(on_tot[1]-off_tot[1])/on_tot[0]:>+8.3f}")


if __name__ == "__main__":
    main()
