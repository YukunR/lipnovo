"""Stage-0 unified per-class path-scoring harness (training-free).

Validates the explicit per-class shortlist decode + calibrated unified-score
arbitration on the GROUPED DEV split, then reports on whichever checkpoint is
given. Decode-once / sweep-offline: each DEV sample's shortlist is decoded once
(one forced-class complete path per shortlisted class) and the per-class term
values are cached; calibration is fit on the DEV *calibration* fold and the
arbitration weights are swept on the DEV *select* fold (so calibration + weight
selection never share rows). Incremental terms: ll -> +prior -> +mass -> +frag.
Differences vs a matched baseline (standard decode) are reported with a paired
CLUSTER bootstrap (resampled by connected component).

Run on the two v4 checkpoints:
  CKPT=runs/v4-combo/best.pt      CONFIG=configs/v4-combo.yaml       python scripts/19_class_path_ab.py
  CKPT=runs/v4-class-ion-2b/best.pt CONFIG=configs/v4-class-ion-2b.yaml python scripts/19_class_path_ab.py

PROBE_LIMIT=N caps DEV rows per split for a quick smoke test.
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
from lipnovo.decode import beam_search_shortlist, decode_batch, _set_adduct_in
from lipnovo.grouped_split import (load_grouped_split, role_rows,
                                   dev_fold_map, dev_comp_map)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CONFUSER = {"CAR": "FA", "PC": "SPB"}
GROUPED = "data_processed/grouped_split.json"


# --------------------------------------------------------------------------- #
# model / data loading (mirrors scripts/17)
# --------------------------------------------------------------------------- #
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
    if cfg["model"].get("class_head"):
        cvids = torch.tensor([vocab.stoi[c] for c in train_classes], dtype=torch.long)
    model = build_model(cfg, len(vocab), vocab.pad_id, len(meta["adducts"]),
                        len(meta["polarity"]), n_classes=n_classes,
                        class_vocab_ids=cvids).to(DEVICE)
    miss, unexp = model.load_state_dict(ck["model"], strict=False)
    assert not unexp, f"unexpected keys: {list(unexp)[:5]}"
    model.eval()
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))
    legends = (meta["adducts"], meta["label_source"], meta["polarity"])
    return cfg, vocab, masks, mass_model, model, legends, proc


def build_cat_of(proc: Path, vocab: Vocab, sample=200_000):
    """{class_vocab_id -> category_vocab_id} from train target tokens (one pass)."""
    d = proc / "train"
    tokens = np.load(d / "tokens.npy", mmap_mode="r")
    tok_off = np.load(d / "tok_off.npy")
    n = min(len(tok_off) - 1, sample)
    cat_of = {}
    for i in range(n):
        ids = tokens[tok_off[i]:tok_off[i + 1]]
        if len(ids) >= 2:
            cat_id, cls_id = int(ids[0]), int(ids[1])
            if cls_id in vocab.id_set(vocab.role_class) and cls_id not in cat_of:
                cat_of[cls_id] = cat_id
    return cat_of


def build_confusion(vocab: Vocab):
    """{class_vocab_id -> [confuser_vocab_ids]} for the static, gold-independent
    confusion expansion (CAR<->FA, PC<->SPB)."""
    pairs = [("CAR", "FA"), ("PC", "SPB")]
    conf = defaultdict(list)
    for a, b in pairs:
        if a in vocab.stoi and b in vocab.stoi:
            conf[vocab.stoi[a]].append(vocab.stoi[b])
            conf[vocab.stoi[b]].append(vocab.stoi[a])
    return dict(conf)


def dev_loader(proc, split, vocab, cfg, gsplit, limit=0):
    """Subset loader over the DEV rows of ``split`` (+ fold/comp maps)."""
    rows = role_rows(gsplit, "dev", split)
    if rows.size == 0:
        return None, {}, {}
    folds = dev_fold_map(gsplit, split)
    comps = dev_comp_map(gsplit, split)
    if limit and rows.size > limit:
        rows = np.array(sorted(np.random.default_rng(0).permutation(rows)[:limit].tolist()))
    ds = LipidSpectraDataset(proc / split, vocab, augment=None,
                             max_tokens=cfg["data"]["max_tokens"])
    ds = Subset(ds, [int(i) for i in rows])
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                        num_workers=2, collate_fn=partial(collate, pad_id=vocab.pad_id))
    return loader, folds, comps


# --------------------------------------------------------------------------- #
# collection: decode each DEV sample's shortlist once, cache per-class terms
# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect(model, loader, folds, comps, split_tag, vocab, masks, mass_model,
            legends, cfg, cat_of, confusion):
    adl, ls_legend, poll = legends
    records = []
    nb = 0
    for batch in loader:
        nb += 1
        if nb % 5 == 0:
            print(f"  [{split_tag}] batch {nb}: {len(records)} records", flush=True)
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        _set_adduct_in(batch, torch.zeros_like(batch["adduct"]))      # deploy: adduct hidden
        res = beam_search_shortlist(
            model, batch, vocab, masks, cfg, mass_model, adl, device=DEVICE,
            enforce_sum=True, infer_adduct=True, polarity_legend=poll,
            cat_of=cat_of, confusion=confusion)
        # standard baseline decode (matched), adduct hidden
        base = decode_batch(model, batch, vocab, masks, cfg, mass_model, adl, poll,
                            device=DEVICE, enforce_sum=True, adduct_known=False)
        tgt = batch["target"].cpu().tolist()
        idxs = batch["index"].cpu().tolist()
        for j, r in enumerate(res):
            gold = parse_tokens([vocab.tokens[i] for i in tgt[j] if i != vocab.pad_id])
            terms = {}
            for c in r["candidates"]:
                cls = c["comp"].lipid_class
                if cls is None:
                    continue
                terms[cls] = (c["logprob_norm"], c.get("class_prior_lp"),
                              bool(c.get("mass_ok")), c.get("frag_score"))
            ridx = int(idxs[j])
            records.append({
                "split": split_tag, "idx": ridx,
                "gold": gold.lipid_class,
                "fold": folds.get(ridx, 1), "comp": (split_tag, comps.get(ridx, -ridx)),
                "terms": terms,
                "base_class": (base[j]["comp"].lipid_class if base[j]["comp"] else None),
            })
    return records


# --------------------------------------------------------------------------- #
# calibration + offline weight sweep + cluster bootstrap
# --------------------------------------------------------------------------- #
def fit_calib(records):
    """Per-term mean/std over calibration-fold candidate values."""
    buf = {"ll": [], "prior": [], "frag": []}
    for r in records:
        if r["fold"] != 0:
            continue
        for cls, (ll, prior, mass_ok, frag) in r["terms"].items():
            buf["ll"].append(ll)
            if prior is not None and np.isfinite(prior):
                buf["prior"].append(prior)
            if frag is not None and np.isfinite(frag):
                buf["frag"].append(frag)
    calib = {}
    for k, v in buf.items():
        if v:
            calib[k] = {"mean": float(np.mean(v)), "std": float(np.std(v) or 1.0)}
    return calib


def _z(x, c):
    if x is None or not np.isfinite(x):
        return 0.0
    if not c:
        return float(x)
    return (float(x) - c["mean"]) / (c["std"] or 1.0)


def predict(records, w, calib, fold=None):
    """Argmax-U class per record; returns list of (gold, pred, comp)."""
    out = []
    for r in records:
        if fold is not None and r["fold"] != fold:
            continue
        best_cls, best_u = None, -1e30
        for cls, (ll, prior, mass_ok, frag) in r["terms"].items():
            u = _z(ll, calib.get("ll"))
            if w["p"]:
                u += w["p"] * _z(prior, calib.get("prior"))
            if w["m"]:
                u += w["m"] * (0.0 if mass_ok else -1.0)
            if w["f"]:
                u += w["f"] * _z(frag, calib.get("frag"))
            if u > best_u:
                best_u, best_cls = u, cls
        out.append((r["gold"], best_cls, r["comp"]))
    return out


def class_acc(preds, klass=None):
    n = c = 0
    for gold, pred, _comp in preds:
        if klass is not None and gold != klass:
            continue
        if gold is None:
            continue
        n += 1; c += int(pred == gold)
    return c, n


def cluster_bootstrap(preds_a, preds_b, klass=None, n_boot=2000, seed=0):
    """Paired cluster bootstrap of (acc_b - acc_a); resample by component.
    Returns (delta, lo, hi) 95% CI."""
    rng = np.random.default_rng(seed)
    by_comp = defaultdict(list)
    for (ga, pa, ca), (gb, pb, cb) in zip(preds_a, preds_b):
        if klass is not None and ga != klass:
            continue
        if ga is None:
            continue
        by_comp[ca].append((int(pa == ga), int(pb == gb)))
    comps = list(by_comp.values())
    if not comps:
        return 0.0, 0.0, 0.0
    flat = [x for c in comps for x in c]
    base = np.mean([b - a for a, b in flat])
    deltas = []
    K = len(comps)
    for _ in range(n_boot):
        pick = rng.integers(0, K, K)
        rows = [x for i in pick for x in comps[i]]
        a = np.mean([r[0] for r in rows]); b = np.mean([r[1] for r in rows])
        deltas.append(b - a)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(base), float(lo), float(hi)


def main():
    ckpt = os.environ.get("CKPT", "runs/v4-combo/best.pt")
    config = os.environ.get("CONFIG", "configs/v4-combo.yaml")
    limit = int(os.environ.get("PROBE_LIMIT", "0"))
    print("=" * 74)
    print(f"STAGE-0 class-path A/B   ckpt={ckpt}  config={config}  device={DEVICE}")

    cfg, vocab, masks, mm, model, legends, proc = load_model(config, ckpt)
    has_head = cfg["model"].get("class_head", False)
    cat_of = build_cat_of(proc, vocab)
    confusion = build_confusion(vocab)
    gsplit = load_grouped_split(GROUPED)
    print(f"class_head={has_head}  cat_of={len(cat_of)} classes  "
          f"confusion pairs={ {vocab.tokens[k]:[vocab.tokens[x] for x in v] for k,v in confusion.items()} }")

    records = []
    for split in ("val", "test"):
        loader, folds, comps = dev_loader(proc, split, vocab, cfg, gsplit, limit)
        if loader is None:
            continue
        records += collect(model, loader, folds, comps, split, vocab, masks, mm,
                           legends, cfg, cat_of, confusion)
    n_cal = sum(1 for r in records if r["fold"] == 0)
    n_sel = sum(1 for r in records if r["fold"] == 1)
    print(f"DEV records: {len(records)} (calibration {n_cal} / select {n_sel})")

    calib = fit_calib(records)
    print(f"calibration (fold0): { {k: (round(v['mean'],3), round(v['std'],3)) for k,v in calib.items()} }")

    # incremental term sweeps (weights swept on the SELECT fold)
    grids = {"ll-only": [dict(p=0, m=0, f=0)],
             "+prior": [dict(p=p, m=0, f=0) for p in (0.5, 1, 2, 4)] if has_head else [],
             "+mass": [dict(p=0, m=mm_, f=0) for mm_ in (0.5, 1, 2)],
             "+frag": [dict(p=0, m=0, f=f) for f in (0.5, 1, 2)]}

    base_preds = [(r["gold"], r["base_class"], r["comp"]) for r in records
                  if r["fold"] == 1]
    bc, bn = class_acc(base_preds)
    bcar = class_acc(base_preds, "CAR"); bpc = class_acc(base_preds, "PC")
    print(f"\n[matched baseline] select-fold class acc {bc}/{bn}={bc/max(bn,1):.3f}  "
          f"CAR {bcar[0]}/{bcar[1]}  PC {bpc[0]}/{bpc[1]}")

    print("\nincremental term sweep (SELECT fold; argmax-U class acc):")
    print(f"  {'variant':<14}{'weights':<14}{'all':>8}{'CAR':>9}{'PC':>9}")
    best = {"name": "ll-only", "w": dict(p=0, m=0, f=0), "acc": -1}
    for name, grid in grids.items():
        for w in grid:
            preds = predict(records, w, calib, fold=1)
            ac, an = class_acc(preds)
            car = class_acc(preds, "CAR"); pc = class_acc(preds, "PC")
            ws = f"p{w['p']} m{w['m']} f{w['f']}"
            car_s = f"{car[0]}/{car[1]}"; pc_s = f"{pc[0]}/{pc[1]}"
            print(f"  {name:<14}{ws:<14}{ac/max(an,1):>8.3f}{car_s:>9}{pc_s:>9}")
            score = car[0] / max(car[1], 1)            # prioritize CAR; report rest
            if score > best["acc"] and ac / max(an, 1) >= bc / max(bn, 1) - 0.01:
                best = {"name": name, "w": w, "acc": score}

    print(f"\nSELECTED (by CAR, no >1pp overall drop vs baseline): {best['name']} {best['w']}")
    sel_preds = predict(records, best["w"], calib, fold=1)
    for klass in (None, "CAR", "PC"):
        d, lo, hi = cluster_bootstrap(base_preds, sel_preds, klass)
        tag = klass or "all"
        print(f"  vs baseline {tag:<5} delta={d:+.3f}  95%CI[{lo:+.3f},{hi:+.3f}]  "
              f"{'NON-INFERIOR/LIFT' if lo > -0.01 else 'regression risk'}")


if __name__ == "__main__":
    main()
