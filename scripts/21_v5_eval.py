"""v5 Stage-3 arm-comparison eval (standard decode on the grouped split).

Two modes:
  dump   : decode the grouped DEV or locked-TEST rows of a checkpoint with the
           standard deployment decode (decode_batch, leakage-free rows), and save
           per-row predictions to runs/<name>_<split>_v5eval.json.
  compare: load two dumps (e.g. an arm vs v5-ctrl) and report paired CLUSTER
           bootstrap deltas (resampled by connected component) on class / species /
           CAR / PC, plus supported-class accuracy and ontology coverage.

Selection happens on DEV; the locked TEST is decoded ONCE for the final winner.

  CKPT=runs/v5-A-local/best.pt CONFIG=configs/v5-A-local.yaml SPLIT=dev \
      python scripts/21_v5_eval.py dump
  python scripts/21_v5_eval.py compare runs/v5-A-local_dev_v5eval.json runs/v5-ctrl_dev_v5eval.json
"""
from __future__ import annotations

import json
import os
import sys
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
from lipnovo.grouped_split import (load_grouped_split, role_rows, dev_fold_map,
                                   dev_comp_map, test_comp_map)
from lipnovo.ontology import load_class_ontology, trainable_class_mask

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONFUSER = {"CAR": "FA", "PC": "SPB"}
GROUPED = "data_processed/grouped_split.json"


def load_model(config, ckpt):
    cfg = load_config(config)
    cfg["decode"]["mass_constrain_sum"] = True
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    meta = json.loads((proc / "train" / "meta.json").read_text())
    ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    train_classes = ck.get("meta", {}).get("classes") or meta["classes"]
    n_classes = len(train_classes)
    cvids = None
    if cfg["model"].get("class_head") or cfg["model"].get("class_logits_source") in ("query", "sum"):
        cvids = torch.tensor([vocab.stoi[c] for c in train_classes], dtype=torch.long)
    model = build_model(cfg, len(vocab), vocab.pad_id, len(meta["adducts"]),
                        len(meta["polarity"]), n_classes=n_classes, class_vocab_ids=cvids).to(DEVICE)
    miss, unexp = model.load_state_dict(ck["model"], strict=False)
    assert not unexp, f"unexpected keys: {list(unexp)[:5]}"
    model.eval()
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))
    legends = (meta["adducts"], meta["label_source"], meta["polarity"])
    return cfg, vocab, masks, mass_model, model, legends, proc, train_classes


@torch.no_grad()
def dump(name, ckpt, config, split_role):
    cfg, vocab, masks, mm, model, legends, proc, train_classes = load_model(config, ckpt)
    adl, ls_legend, poll = legends
    gs = load_grouped_split(GROUPED)
    onto = load_class_ontology(cfg)
    supported = set(train_classes)                       # classes the model can emit
    if onto is not None:
        mask, _ = trainable_class_mask(proc / "train", train_classes, onto)
        # all 26 trainable in v5; supported = ontology classes with >=1 train row
        supported = {onto["classes"][i] for i, ok in enumerate(mask) if ok}

    rows = []
    for split in ("val", "test"):
        ridx = role_rows(gs, split_role, split)
        if ridx.size == 0:
            continue
        comp = (dev_comp_map(gs, split) if split_role == "dev" else test_comp_map(gs, split))
        fold = dev_fold_map(gs, split) if split_role == "dev" else {}
        ds = Subset(LipidSpectraDataset(proc / split, vocab, augment=None,
                                        max_tokens=cfg["data"]["max_tokens"]),
                    [int(i) for i in ridx])
        loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                            num_workers=2, collate_fn=partial(collate, pad_id=vocab.pad_id))
        for batch in loader:
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            res = decode_batch(model, batch, vocab, masks, cfg, mm, adl, poll,
                               device=DEVICE, enforce_sum=True, adduct_known=False)
            tgt = batch["target"].cpu().tolist()
            lsrc = batch["label_source"].cpu().tolist()
            idxs = batch["index"].cpu().tolist()
            for j, r in enumerate(res):
                gold = parse_tokens([vocab.tokens[i] for i in tgt[j] if i != vocab.pad_id])
                pred = r["comp"]
                ri = int(idxs[j])
                rows.append({
                    "split": split, "idx": ri, "source": ls_legend[lsrc[j]],
                    "comp": f"{split}:{comp.get(ri, -ri)}", "fold": fold.get(ri, 1),
                    "gold_class": gold.lipid_class,
                    "pred_class": pred.lipid_class if pred else None,
                    "sp_correct": int(pred is not None and gold.species_key() == pred.species_key()),
                    "mol_correct": int(pred is not None and gold.molecular_key() == pred.molecular_key()),
                    "supported": int(gold.lipid_class in supported),
                })
    out = Path(f"runs/{name}_{split_role}_v5eval.json")
    out.write_text(json.dumps(rows), encoding="utf-8")
    report(rows, f"{name} [{split_role}]")
    print(f"wrote {out} ({len(rows)} rows)")


def _acc(rows, key, cls=None, source=None, fold=None, supported_only=True):
    n = c = 0
    for r in rows:
        if supported_only and not r["supported"]:
            continue
        if cls is not None and r["gold_class"] != cls:
            continue
        if source is not None and r["source"] != source:
            continue
        if fold is not None and r["fold"] != fold:
            continue
        n += 1
        c += (int(r["pred_class"] == r["gold_class"]) if key == "class" else r[key])
    return c, n


def report(rows, tag):
    print(f"\n### {tag}  (n={len(rows)})")
    unsupported = sum(1 for r in rows if not r["supported"])
    classes = {r["gold_class"] for r in rows}
    cov = sum(1 for cl in classes if any(r["gold_class"] == cl and r["supported"] for r in rows)) / max(len(classes), 1)
    print(f"  ontology coverage={cov:.3f}  unsupported rows={unsupported}")
    for src in (None, "curated", "library"):
        cc, cn = _acc(rows, "class", source=src)
        sc, sn = _acc(rows, "sp_correct", source=src)
        mc, mn = _acc(rows, "mol_correct", source=src)
        print(f"  src={src or 'all':<8} class={cc/max(cn,1):.3f} species={sc/max(sn,1):.3f} "
              f"molec={mc/max(mn,1):.3f}  (n={cn})")
    for gc in CONFUSER:
        for src in ("curated", "library"):
            cc, cn = _acc(rows, "class", cls=gc, source=src)
            if cn:
                conf = sum(1 for r in rows if r["gold_class"] == gc and r["source"] == src
                           and r["pred_class"] == CONFUSER[gc])
                print(f"  {gc}/{src}: class={cc}/{cn}={cc/cn:.3f}  ->{CONFUSER[gc]}={conf}")


def cluster_bootstrap(rows_a, rows_b, key, cls=None, source=None, n_boot=2000, seed=0):
    """paired cluster bootstrap of (B - A) on `key` correctness, by component."""
    rng = np.random.default_rng(seed)
    a_by = {(r["split"], r["idx"]): r for r in rows_a}
    by_comp = defaultdict(list)
    for rb in rows_b:
        ra = a_by.get((rb["split"], rb["idx"]))
        if ra is None or not rb["supported"]:
            continue
        if cls is not None and rb["gold_class"] != cls:
            continue
        if source is not None and rb["source"] != source:
            continue
        av = int(ra["pred_class"] == ra["gold_class"]) if key == "class" else ra[key]
        bv = int(rb["pred_class"] == rb["gold_class"]) if key == "class" else rb[key]
        by_comp[rb["comp"]].append((av, bv))
    comps = list(by_comp.values())
    if not comps:
        return 0.0, 0.0, 0.0, 0
    flat = [x for c in comps for x in c]
    base = np.mean([b - a for a, b in flat])
    K = len(comps); deltas = []
    for _ in range(n_boot):
        pick = rng.integers(0, K, K)
        r = [x for i in pick for x in comps[i]]
        deltas.append(np.mean([y[1] for y in r]) - np.mean([y[0] for y in r]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(base), float(lo), float(hi), len(flat)


def compare(dump_b, dump_a):
    rows_b = json.loads(Path(dump_b).read_text())
    rows_a = json.loads(Path(dump_a).read_text())
    print(f"\n=== COMPARE  B={Path(dump_b).stem}  vs  A={Path(dump_a).stem} ===")
    print("(delta = B - A, paired cluster bootstrap by component, 95% CI)")
    for key in ("class", "sp_correct", "mol_correct"):
        d, lo, hi, n = cluster_bootstrap(rows_a, rows_b, key)
        verdict = "LIFT" if lo > 0 else ("non-inferior" if lo > -0.01 else "regression")
        print(f"  {key:<12} delta={d:+.3f} CI[{lo:+.3f},{hi:+.3f}] n={n}  {verdict}")
    for gc in CONFUSER:
        for src in ("curated", "library"):
            d, lo, hi, n = cluster_bootstrap(rows_a, rows_b, "class", cls=gc, source=src)
            if n:
                print(f"  {gc}/{src} class delta={d:+.3f} CI[{lo:+.3f},{hi:+.3f}] n={n}")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
        return
    name = os.environ.get("NAME") or Path(os.environ["CONFIG"]).stem
    dump(name, os.environ["CKPT"], os.environ["CONFIG"], os.environ.get("SPLIT", "dev"))


if __name__ == "__main__":
    main()
