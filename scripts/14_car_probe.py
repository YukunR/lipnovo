"""CAR (acylcarnitine) failure diagnosis on curated/sp-novel.

CAR is the dominant curated/sp-novel residual (n=66, class 0.545). This probe
answers: (a) when CAR is misclassified, WHAT class does it become (confusion);
(b) is it a mass-cascade failure (wrong class still fits precursor mass) or an
ion-resolution failure (the CAR 85.03 ion IS present but the model ignores it);
(c) is the gold adduct being inferred correctly (CAR is [M+H]+).

  python scripts/14_car_probe.py --ckpt runs/v4-diag/step_36000.pt --config configs/v4-diag.yaml
"""
from __future__ import annotations
import argparse, json, sys
from collections import Counter, defaultdict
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

CAR_IONS = [85.03, 144.11, 144.08]   # positive-mode CAR diagnostics
TOL = 0.02


def ion_present(mz, mask, target, tol=TOL):
    for m, k in zip(mz, mask):
        if k:
            continue
        if abs(float(m) - target) <= tol:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--config", default="configs/v4-diag.yaml")
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gold-class", default="CAR")
    args = ap.parse_args()
    GC = args.gold_class

    cfg = load_config(args.config)
    cfg["decode"]["mass_constrain_sum"] = True
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    meta = json.loads((proc / args.split / "meta.json").read_text())
    adduct_legend = meta["adducts"]; ls_legend = meta["label_source"]
    polarity_legend = meta["polarity"]
    ls_idx = {n: i for i, n in enumerate(ls_legend)}

    # primary diagnostic ion = the highest-freq positive-mode 'ion' entry for GC
    tbl = json.load(open("data_processed/class_diagnostic_ions.json"))["classes"]
    pos = [e for e in tbl.get(GC, {}).get("positive", []) if e["kind"] == "ion"]
    pos.sort(key=lambda e: -e["freq"])
    PRIMARY = pos[0]["value"] if pos else None
    print(f"[gold-class={GC}] primary positive diagnostic ion = {PRIMARY}")

    model = build_model(cfg, len(vocab), vocab.pad_id,
                        len(meta["adducts"]), len(meta["polarity"])).to(device)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"]); model.eval()
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))
    sp_seen, _ = load_seen_sets(proc / "train")

    ds = LipidSpectraDataset(proc / args.split, vocab, augment=None,
                             max_tokens=cfg["data"]["max_tokens"])
    cur_id = ls_idx.get("curated")
    cur_rows = [i for i in range(ds.n) if int(ds.label_source[i]) == cur_id]
    loader = DataLoader(Subset(ds, cur_rows), batch_size=64, shuffle=False,
                        num_workers=2, collate_fn=partial(collate, pad_id=vocab.pad_id))

    confusion = Counter()        # gold class -> pred class
    bucket = defaultdict(int)    # ion_present x class_correct
    adduct_conf = Counter()
    n_car = 0
    massok_wrong = 0; wrong = 0
    examples = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            results = decode_batch(model, batch, vocab, masks, cfg, mass_model,
                                   adduct_legend, polarity_legend, device=device,
                                   enforce_sum=True, adduct_known=False)
            tgt = batch["target"].cpu().tolist()
            mz = batch["mz"].cpu().numpy(); pm = batch["peak_mask"].cpu().numpy()
            pol = batch["polarity"].cpu().tolist()
            gad = batch["adduct"].cpu().tolist()
            for j, res in enumerate(results):
                gold = parse_tokens([vocab.tokens[i] for i in tgt[j]
                                     if i != vocab.pad_id])
                if repr(gold.species_key()) in sp_seen:
                    continue
                if gold.lipid_class != GC:
                    continue
                n_car += 1
                pred = res["comp"]
                pc = pred.lipid_class if pred is not None else None
                correct = int(pc == GC)
                confusion[pc or "<none>"] += 1
                has = ion_present(mz[j], pm[j], PRIMARY) if PRIMARY else False
                bucket[(has, bool(correct))] += 1
                adduct_conf[(adduct_legend[gad[j]], bool(correct))] += 1
                massok = res.get("mass_ok")
                if not correct:
                    wrong += 1
                    if massok:
                        massok_wrong += 1
                    if len(examples) < 12:
                        examples.append((gold.species_key(), pc,
                                         pred.species_key() if pred else None,
                                         has, adduct_legend[gad[j]],
                                         polarity_legend[pol[j]]))

    print(f"=== {GC} on curated/sp-novel: n={n_car}, class acc={confusion[GC]/max(n_car,1):.3f} ===")
    print(f"\n-- gold {GC} -> predicted class (confusion) --")
    for c, k in confusion.most_common():
        print(f"   {c:<10} {k:>4}  ({k/n_car:.3f})")
    print(f"\n-- primary ion {PRIMARY} present?  x  class correct? --")
    for has in (True, False):
        for cor in (True, False):
            print(f"   ion={str(has):<5} correct={str(cor):<5}: {bucket[(has,cor)]:>4}")
    p_has = sum(bucket[(True,c)] for c in (True,False))
    print(f"   -> ion {PRIMARY} present in {p_has}/{n_car} = {p_has/max(n_car,1):.3f} of {GC} rows")
    if p_has:
        print(f"   -> class acc WHEN ion present: {bucket[(True,True)]/p_has:.3f}")
    print(f"\n-- among {wrong} misclassified CAR: {massok_wrong} were still mass_ok "
          f"(wrong class fits precursor mass = cascade) --")
    print("\n-- gold adduct x correct --")
    for (a, cor), k in adduct_conf.most_common():
        print(f"   {a:<12} correct={str(cor):<5}: {k:>4}")
    print("\n-- example misclassified CAR (gold_sp, pred_class, pred_sp, ion85, gold_adduct, polarity) --")
    for e in examples:
        print("  ", e)


if __name__ == "__main__":
    main()
