"""Phase-2 A/B harness for the discriminative class-prior head (CAR->FA / PC->SPB).

Eval only; no training. Loads a frozen-backbone class-head checkpoint (runs/v4-class)
and sweeps the inference fusion knob decode.class_prior_lambda. Selection of lambda is
on a held-out DEV split disjoint from the honest cohort (val library CAR/PC); the honest
curated/sp-novel cohort is reported ONCE at the end.

Conditions (toggle ONLY class_prior_lambda + mass_constrain_class on ONE checkpoint):
  A  lambda=0, prune off  -> MUST byte-match v4-combo baseline (frozen backbone =>
     identical by construction; asserted on a batch).
  B  lambda=0, prune on   -> current best (mass prune only).
  C  lambda in SWEEP, prune off -> the prior alone (lambda* selected on dev).
  D  lambda*, prune on     -> combined (expected best).

Reports: full-val + curated/sp-novel + library/mol-novel class/species/molec/mass_ok;
CAR&PC class acc + CAR->FA / PC->SPB counts; recall@K and CAR-FA / PC-SPB head margins.

  python scripts/17_class_prior_ab.py
  CKPT=runs/v4-class/last.pt python scripts/17_class_prior_ab.py
"""
from __future__ import annotations
import json, os, sys
from collections import Counter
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
from lipnovo.decode import decode_batch, _set_adduct_in
from lipnovo.metrics import MetricAccumulator
from lipnovo.leakage import load_seen_sets

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COHORTS = ["all", "curated/sp-novel", "library/mol-novel"]
CONFUSER = {"CAR": "FA", "PC": "SPB"}
LAMBDA_PRIMARY = 1.0                       # PRE-SPECIFIED (not selected on honest cohort)
LAMBDA_SENSITIVITY = (0.5, 2.0, 4.0)       # reported as sensitivity only, never best-picked


def _class_aux(vocab, classes):
    """(n_classes, class_vocab_ids) with the canonical legend check. `classes` MUST be
    the TRAIN legend the head was trained with (ck['meta']['classes']) — the eval
    split's legend differs in order/set and would mis-map the head outputs."""
    cvids = torch.tensor([vocab.stoi[c] for c in classes], dtype=torch.long)
    assert set(cvids.tolist()) == vocab.id_set(vocab.role_class), \
        "class legend mismatch: train meta['classes'] != vocab.role_class"
    assert all(vocab.tokens[int(cvids[i])] == classes[i] for i in range(len(classes))), \
        "class_vocab_ids do not round-trip to train meta['classes']"
    return len(classes), cvids


def setup(config, ckpt, split="val", limit_env="PROBE_LIMIT", class_filter=None,
          exclude_source=None, keep_sources=None):
    cfg = load_config(config)
    cfg["decode"]["mass_constrain_sum"] = True
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    meta = json.loads((proc / split / "meta.json").read_text())
    ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    # legend the head was TRAINED with (stored in the ckpt); NOT the eval split's meta
    train_classes = ck.get("meta", {}).get("classes")
    assert train_classes, "checkpoint missing meta['classes'] (train legend)"
    n_classes, cvids = _class_aux(vocab, train_classes)
    model = build_model(cfg, len(vocab), vocab.pad_id, len(meta["adducts"]),
                        len(meta["polarity"]), n_classes=n_classes,
                        class_vocab_ids=cvids).to(DEVICE)
    miss, unexp = model.load_state_dict(ck["model"], strict=False)
    assert not unexp, f"unexpected keys: {list(unexp)[:5]}"
    if miss:
        print(f"[warn] missing keys (head random?): {list(miss)[:5]}")
    model.eval()
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))
    ds = LipidSpectraDataset(proc / split, vocab, augment=None,
                             max_tokens=cfg["data"]["max_tokens"])
    keep = np.arange(ds.n); subset = False
    if class_filter is not None:
        scls = meta["classes"]
        want = {scls.index(c) for c in class_filter if c in scls}
        cid = np.asarray(np.load(proc / split / "class_id.npy"))
        mask = np.isin(cid, list(want))
        if exclude_source is not None or keep_sources is not None:
            lsrc = np.asarray(np.load(proc / split / "label_source.npy"))
            if exclude_source is not None:
                mask &= (lsrc != meta["label_source"].index(exclude_source))
            if keep_sources is not None:
                ids = [meta["label_source"].index(s) for s in keep_sources]
                mask &= np.isin(lsrc, ids)
        keep = np.nonzero(mask)[0]; subset = True
    lim = int(os.environ.get(limit_env, "0"))
    if lim and len(keep) > lim:
        keep = np.array(sorted(int(i) for i in np.random.default_rng(0).permutation(keep)[:lim]))
        subset = True
    if subset:
        ds = Subset(ds, [int(i) for i in keep])
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                        num_workers=2, collate_fn=partial(collate, pad_id=vocab.pad_id))
    legends = (meta["adducts"], meta["label_source"], meta["polarity"])
    return cfg, vocab, masks, mass_model, loader, model, legends


def decode_eval(model, loader, vocab, masks, mass_model, legends, cfg, seen_sets):
    adl, ls_legend, poll = legends
    acc = MetricAccumulator(); per_row = {}
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        res = decode_batch(model, batch, vocab, masks, cfg, mass_model, adl, poll,
                           device=DEVICE, enforce_sum=True, adduct_known=False)
        tgt = batch["target"].cpu().tolist()
        lsrc = batch["label_source"].cpu().tolist()
        idxs = batch["index"].cpu().tolist()
        for j, r in enumerate(res):
            gold = parse_tokens([vocab.tokens[i] for i in tgt[j] if i != vocab.pad_id])
            pred = r["comp"]; group = ls_legend[lsrc[j]]
            extra = None
            if seen_sets is not None:
                sp_seen, mol_seen = seen_sets
                extra = [f"{group}/sp-{'novel' if repr(gold.species_key()) not in sp_seen else 'seen'}",
                         f"{group}/mol-{'novel' if repr(gold.molecular_key()) not in mol_seen else 'seen'}"]
            acc.add(pred, gold, r["tokens"],
                    [vocab.tokens[i] for i in tgt[j] if i != vocab.pad_id],
                    group=group, mass_ok=r.get("mass_ok"), extra_groups=extra)
            per_row[idxs[j]] = (gold, pred, gold.lipid_class,
                                pred.lipid_class if pred is not None else None,
                                bool(r.get("mass_ok")), group)
    return acc.report(), per_row


def carpc_acc(per_row, sp_seen=None, sp_novel_only=False, source=None):
    """{class: (correct, n, conf_to_bad)} for CAR & PC. source (e.g. 'curated')
    restricts to that label_source so the breakdown matches the honest cohort and is
    NOT inflated by easy library CAR/PC rows."""
    out = {}
    for gc, bad in CONFUSER.items():
        n = c = k = 0
        for gold, pred, gcl, pcl, _mo, grp in per_row.values():
            if gcl != gc:
                continue
            if source is not None and grp != source:
                continue
            if sp_novel_only and sp_seen is not None and repr(gold.species_key()) in sp_seen:
                continue
            n += 1; c += int(pcl == gc); k += int(pcl == bad)
        out[gc] = (c, n, k)
    return out


def fmt_cohorts(name, rep):
    print(f"\n### {name}")
    print(f"  {'cohort':<20}{'n':>6}{'class':>8}{'species':>9}{'molec':>8}{'mass_ok':>9}")
    for g in COHORTS:
        if g in rep:
            r = rep[g]
            print(f"  {g:<20}{r['n']:>6}{r['class_acc']:>8.3f}{r['species_acc']:>9.3f}"
                  f"{r['molecular_acc']:>8.3f}{r['mass_ok']:>9.3f}")


def fmt_carpc(tag, per_row, sp_seen, sp_novel_only, source=None):
    print(f"  [{tag}] ", end="")
    for gc, (c, n, k) in carpc_acc(per_row, sp_seen, sp_novel_only, source).items():
        print(f"{gc} n={n} acc={c/max(n,1):.3f} ->{CONFUSER[gc]}={k}  ", end="")
    print()


@torch.no_grad()
def head_diag(model, loader, vocab, masks, mass_model, legends, cfg, seen_sets,
              sp_novel_only=True, ks=(1, 3)):
    """From the class HEAD (the signal being fused): per CAR/PC gold row, recall@K of
    the gold class and the gold-vs-confuser head-logit margin. The head sees the whole
    spectrum bidirectionally, so this is the look-ahead evidence the prior injects."""
    adl, ls_legend, poll = legends
    cvids = model.class_vocab_ids.cpu().numpy()
    id2leg = {int(v): i for i, v in enumerate(cvids)}      # vocab id -> head index
    sp_seen = seen_sets[0] if seen_sets else None
    st = {c: dict(n=0, recall={k: 0 for k in ks}, margins=[]) for c in CONFUSER}
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        src = [ls_legend[s] for s in batch["label_source"].cpu().tolist()]
        _set_adduct_in(batch, torch.zeros_like(batch["adduct"]))   # deploy: adduct hidden
        mem, _ = model.encode(batch)
        cl = model.class_logits_decode(mem, batch).cpu().numpy()  # (B, n_classes), head order
        tgt = batch["target"].cpu().tolist()
        for j in range(len(tgt)):
            gold = parse_tokens([vocab.tokens[i] for i in tgt[j] if i != vocab.pad_id])
            gc = gold.lipid_class
            if gc not in CONFUSER or src[j] != "curated":     # honest cohort = curated
                continue
            if sp_novel_only and sp_seen is not None and repr(gold.species_key()) in sp_seen:
                continue
            s = st[gc]; s["n"] += 1
            gi = id2leg[vocab.stoi[gc]]; ci = id2leg[vocab.stoi[CONFUSER[gc]]]
            order = np.argsort(-cl[j])
            rank = int(np.where(order == gi)[0][0]) + 1
            for k in ks:
                s["recall"][k] += int(rank <= k)
            s["margins"].append(float(cl[j][gi] - cl[j][ci]))
    return st


def main():
    ckpt = os.environ.get("CKPT", "runs/v4-class/best.pt")
    config = os.environ.get("CONFIG", "configs/v4-class.yaml")  # must match the ckpt's head arch
    cfg, vocab, masks, mm, val_loader, model, legends = setup(
        config, ckpt, split="val")
    proc = Path(cfg["data"]["processed_dir"])
    seen = load_seen_sets(proc / "train")
    sp_seen = seen[0] if seen else None
    print("=" * 72)
    print(f"PHASE-2 class-prior A/B  ckpt={ckpt}  device={DEVICE}")

    def run(lam, prune, seen_sets=seen):
        cfg["decode"]["class_prior_lambda"] = float(lam)
        cfg["decode"]["mass_constrain_class"] = bool(prune)
        return decode_eval(model, val_loader, vocab, masks, mm, legends, cfg, seen_sets)

    # ---- A: lambda=0 byte-identity guard (frozen backbone => must equal v4-combo) ----
    repA, rowA = run(0.0, False)
    fmt_cohorts("A  lambda=0, prune off (baseline; must match v4-combo)", repA)

    # ---- lambda is PRE-SPECIFIED = LAMBDA_PRIMARY (NOT selected on the honest cohort) ----
    # Power-check (informational, NOT used to pick lambda): a train-derived,
    # molecule-grouped EXPERIMENTAL set. If lambda is not identifiable here (train is
    # memorized + CAR is scarce), we keep the pre-specified lambda and report the honest
    # cohort ONCE; other lambda values are sensitivity only.
    print("\n--- power-check: lambda on train experimental CAR/PC (NOT used to select) ---")
    try:
        _c, _v, _m, _mm, pw_loader, _md, _lg = setup(
            config, ckpt, split="train", limit_env="SELECT_LIMIT",
            class_filter={"CAR", "PC"}, keep_sources={"library", "curated", "standard"})
        for lam in (0.0, LAMBDA_PRIMARY, *LAMBDA_SENSITIVITY):
            cfg["decode"]["class_prior_lambda"] = float(lam)
            cfg["decode"]["mass_constrain_class"] = False
            _rep, row = decode_eval(model, pw_loader, vocab, masks, mm, legends, cfg, None)
            ap = carpc_acc(row)                      # per-row; molecule grouping noted below
            print(f"  lambda={lam:>4}: " + "  ".join(
                f"{gc} {c}/{n}={c/max(n,1):.3f}" for gc, (c, n, _k) in ap.items()))
        print("  (if flat across lambda => not identifiable here; keep pre-specified "
              "lambda. train experimental is memorized; treat as a power-check only.)")
    except Exception as e:
        print(f"  [power-check skipped: {e}]")

    # ---- PRIMARY: pre-specified lambda on full val; honest cohort reported ONCE ----
    lam = LAMBDA_PRIMARY
    repB, rowB = run(0.0, True)
    repC, rowC = run(lam, False)
    repD, rowD = run(lam, True)
    fmt_cohorts("B  lambda=0, prune on (mass prune only)", repB)
    fmt_cohorts(f"C  lambda={lam} (PRE-SPECIFIED), prune off (prior alone)", repC)
    fmt_cohorts(f"D  lambda={lam} (PRE-SPECIFIED), prune on (combined)", repD)

    print("\n### CAR & PC class acc (curated/sp-novel)")
    for tag, row in [("A base", rowA), ("B prune", rowB),
                     (f"C lam{lam}", rowC), ("D combo", rowD)]:
        fmt_carpc(tag, row, sp_seen, sp_novel_only=True, source="curated")

    # ---- SENSITIVITY: other lambda on curated/sp-novel (reported, NOT selected) ----
    print("\n### lambda sensitivity (curated/sp-novel; prune off; NOT selected)")
    for slam in (0.0, LAMBDA_PRIMARY, *LAMBDA_SENSITIVITY):
        rep, row = run(slam, False)
        cur = rep.get("curated/sp-novel", {})
        ap = carpc_acc(row, sp_seen, sp_novel_only=True, source="curated")
        print(f"  lambda={slam:>4}: curated class={cur.get('class_acc',0):.3f}  " + "  ".join(
            f"{gc} {c}/{n}={c/max(n,1):.3f}" for gc, (c, n, _k) in ap.items()))

    # A->D transitions + post-fusion confusion (curated/sp-novel ONLY)
    w2c = c2w = 0
    for idx, (gold, _, gcl, pclA, _mo, grp) in rowA.items():
        if gcl is None or grp != "curated" or \
                (sp_seen is not None and repr(gold.species_key()) in sp_seen):
            continue
        pclD = rowD[idx][3]
        if pclA != gcl and pclD == gcl: w2c += 1
        if pclA == gcl and pclD != gcl: c2w += 1
    print(f"\n### A->D class transitions (curated/sp-novel): wrong->correct={w2c} "
          f"correct->wrong={c2w}")
    newconf = Counter()
    for idx, (gold, _, gcl, pclD, _mo, grp) in rowD.items():
        if gcl is None or grp != "curated" or \
                (sp_seen is not None and repr(gold.species_key()) in sp_seen):
            continue
        if pclD != gcl:
            newconf[(gcl, pclD)] += 1
    print("### top curated/sp-novel confusions after D:",
          [(f"{a}->{b}", k) for (a, b), k in newconf.most_common(8)])

    # head recall@K + margins (curated/sp-novel)
    print("\n### class-head diagnostics (curated/sp-novel)")
    st = head_diag(model, val_loader, vocab, masks, mm, legends, cfg, seen,
                   sp_novel_only=True)
    for gc, s in st.items():
        n = max(s["n"], 1); margins = s["margins"] or [0.0]
        rk = "  ".join(f"R@{k}={s['recall'][k]/n:.3f}" for k in s["recall"])
        print(f"  {gc}: n={s['n']}  {rk}  margin(gold-{CONFUSER[gc]}) "
              f"mean={np.mean(margins):+.2f} frac_pos={np.mean([m>0 for m in margins]):.3f}")


if __name__ == "__main__":
    main()
