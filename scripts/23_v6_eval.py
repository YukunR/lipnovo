"""v6 three-axis eval: cross_structure / cross_source / strict (sealed).

Adapts scripts/21 to the v6 grouped split (schema >= 2). Selects rows by AXIS and
ROLE across ALL splits (a held-out lab contributes train-origin rows too), decodes
with the standard deployment path, and reports paired cluster-bootstrap deltas
resampled by the axis's grouping unit (component for cross_structure, lab for
cross_source, component|lab for strict).

Discipline: pick on DEV only. The strict TEST is decoded ONCE, after configs
freeze, as the sealed headline — never for selection.

  CKPT=runs/v6-cleanCAR/best.pt CONFIG=configs/v6-cleanCAR.yaml AXIS=cross_source ROLE=dev \
      python scripts/23_v6_eval.py dump
  python scripts/23_v6_eval.py compare \
      runs/v6-cleanCAR_cross_source_dev_v6eval.json runs/v6-cleandrop_cross_source_dev_v6eval.json
"""
from __future__ import annotations

import json
import os
import sys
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
from lipnovo.grouped_split import load_grouped_split, axis_rows, row_group_map
from lipnovo.ontology import load_class_ontology, trainable_class_mask

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONFUSER = {"CAR": "FA", "PC": "SPB"}
AXES = ("cross_structure", "cross_source", "strict")
SPLITS = ("train", "val", "test")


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
    _, unexp = model.load_state_dict(ck["model"], strict=False)
    assert not unexp, f"unexpected keys: {list(unexp)[:5]}"
    model.eval()
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))
    legends = (meta["adducts"], meta["label_source"], meta["polarity"])
    return cfg, vocab, masks, mass_model, model, legends, proc, train_classes


@torch.no_grad()
def dump(name, ckpt, config, axis, role):
    cfg, vocab, masks, mm, model, legends, proc, train_classes = load_model(config, ckpt)
    adl, ls_legend, poll = legends
    gs = load_grouped_split(cfg["data"]["grouped_split_path"])
    assert gs and gs.get("version", 1) >= 2, "need a v6 (schema>=2) grouped split"
    onto = load_class_ontology(cfg)
    supported = set(train_classes)
    if onto is not None:
        mask, _ = trainable_class_mask(proc / "train", train_classes, onto)
        supported = {onto["classes"][i] for i, ok in enumerate(mask) if ok}

    rows = []
    for split in SPLITS:
        ridx = axis_rows(gs, axis, role, split)
        if ridx.size == 0:
            continue
        grp = row_group_map(gs, axis, split)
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
                    "group": f"{split}:{grp.get(ri, -ri)}",
                    "gold_class": gold.lipid_class,
                    "pred_class": pred.lipid_class if pred else None,
                    "sp_correct": int(pred is not None and gold.species_key() == pred.species_key()),
                    "mol_correct": int(pred is not None and gold.molecular_key() == pred.molecular_key()),
                    "supported": int(gold.lipid_class in supported),
                })
    out = Path(f"runs/{name}_{axis}_{role}_v6eval.json")
    out.write_text(json.dumps(rows), encoding="utf-8")
    report(rows, f"{name} [{axis}/{role}]")
    print(f"wrote {out} ({len(rows)} rows)")


def _acc(rows, key, cls=None, source=None, supported_only=True):
    n = c = 0
    for r in rows:
        if supported_only and not r["supported"]:
            continue
        if cls is not None and r["gold_class"] != cls:
            continue
        if source is not None and r["source"] != source:
            continue
        n += 1
        c += (int(r["pred_class"] == r["gold_class"]) if key == "class" else r[key])
    return c, n


def report(rows, tag):
    print(f"\n### {tag}  (n={len(rows)})")
    for src in (None, "curated", "library"):
        cc, cn = _acc(rows, "class", source=src)
        sc, sn = _acc(rows, "sp_correct", source=src)
        mc, mn = _acc(rows, "mol_correct", source=src)
        if cn:
            print(f"  src={src or 'all':<8} class={cc/max(cn,1):.3f} species={sc/max(sn,1):.3f} "
                  f"molec={mc/max(mn,1):.3f}  (n={cn})")
    for gc in CONFUSER:
        cc, cn = _acc(rows, "class", cls=gc)
        if cn:
            conf = sum(1 for r in rows if r["gold_class"] == gc and r["pred_class"] == CONFUSER[gc])
            print(f"  {gc}: class={cc}/{cn}={cc/cn:.3f}  ->{CONFUSER[gc]}={conf}")


def cluster_bootstrap(rows_a, rows_b, key, cls=None, source=None, n_boot=2000, seed=0):
    """Paired cluster bootstrap of (B - A) on `key`, resampled by the axis group."""
    rng = np.random.default_rng(seed)
    a_by = {(r["split"], r["idx"]): r for r in rows_a}
    by_grp = defaultdict(list)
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
        by_grp[rb["group"]].append((av, bv))
    groups = list(by_grp.values())
    if not groups:
        return 0.0, 0.0, 0.0, 0
    flat = [x for g in groups for x in g]
    base = np.mean([b - a for a, b in flat])
    K = len(groups); deltas = []
    for _ in range(n_boot):
        pick = rng.integers(0, K, K)
        r = [x for i in pick for x in groups[i]]
        deltas.append(np.mean([y[1] for y in r]) - np.mean([y[0] for y in r]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(base), float(lo), float(hi), len(flat)


def compare(dump_b, dump_a):
    rows_b = json.loads(Path(dump_b).read_text())
    rows_a = json.loads(Path(dump_a).read_text())
    print(f"\n=== COMPARE  B={Path(dump_b).stem}  vs  A={Path(dump_a).stem} ===")
    print("(delta = B - A, paired cluster bootstrap by axis group, 95% CI)")
    for key in ("class", "sp_correct", "mol_correct"):
        d, lo, hi, n = cluster_bootstrap(rows_a, rows_b, key)
        verdict = "LIFT" if lo > 0 else ("non-inferior" if lo > -0.01 else "regression")
        print(f"  {key:<12} delta={d:+.3f} CI[{lo:+.3f},{hi:+.3f}] n={n}  {verdict}")
    for gc in CONFUSER:
        d, lo, hi, n = cluster_bootstrap(rows_a, rows_b, "class", cls=gc)
        if n:
            print(f"  {gc} class delta={d:+.3f} CI[{lo:+.3f},{hi:+.3f}] n={n}")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
        return
    name = os.environ.get("NAME") or Path(os.environ["CONFIG"]).stem
    axis = os.environ.get("AXIS", "cross_source")
    role = os.environ.get("ROLE", "dev")
    assert axis in AXES, f"AXIS must be one of {AXES}"
    dump(name, os.environ["CKPT"], os.environ["CONFIG"], axis, role)


if __name__ == "__main__":
    main()
