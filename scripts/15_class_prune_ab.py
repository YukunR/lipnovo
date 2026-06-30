"""A/B harness for the class-level mass-feasibility prune (decode.mass_constrain_class)
and the isolated PC ion-center fix. Eval only; no training.

Conditions (adj. 4 — prune A/B on the deployment base v4-combo with D3 OFF; the PC
ion-center fix is isolated on v4-diag, the only model with the D3 feature):
  A = v4-combo  baseline
  B = v4-combo  + class-prune
  C = v4-diag   baseline (PC center as trained, 184.05)
  D = v4-diag   + PC-center fix (buffer patched to 184.0733)

Runs the EXACT deployment decode path: adduct_mode is read from the config (single
here). Reports (adj. 5): full-val + curated/sp-novel + library/mol-novel class/
species/molec/mass_ok; CAR & PC class acc + CAR->FA / PC->SPB counts; A->B class
transitions (base-wrong->prune-correct, base-correct->prune-wrong); gold-class
retention + gold-pruned cases (with inferred-vs-true adduct); class-rank transitions
(gold rank among all classes vs survivors); #feasible-classes-left + fallback rate;
new dominant confusion after FA/SPB removed.

  python scripts/15_class_prune_ab.py
"""
from __future__ import annotations
import json, os, sys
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
from lipnovo.model.grammar import (GrammarMasks, load_class_chaincount,
                                    feasible_class_ids)
from lipnovo.chem.lipid_mass import CompositionMassModel
from lipnovo.decode import (decode_batch, _set_adduct_in, _prior_adduct_ids,
                            _build_mass_ctx, _implied_ppm)
from lipnovo.metrics import MetricAccumulator
from lipnovo.leakage import load_seen_sets

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COHORTS = ["all", "curated/sp-novel", "library/mol-novel"]


def setup(config, ckpt, split="val"):
    cfg = load_config(config)
    cfg["decode"]["mass_constrain_sum"] = True
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    meta = json.loads((proc / split / "meta.json").read_text())
    # If the D3 diag table is enabled, build the model from a CHECKPOINT-COMPATIBLE
    # table: the persisted JSON now has PC=184.0733, but the feature set is deduped
    # across classes (PC's 184.05 was shared with SM's phosphocholine), so the edit
    # changes the buffer COUNT vs the trained checkpoint. Snap PC back to 184.05 for
    # the build (matches training); the PC fix is then applied as a post-load buffer
    # patch in condition D (deployment-relevant, size-preserving).
    if cfg["model"].get("class_diag_feats"):
        from lipnovo.model.grammar import load_class_diagnostic_ions
        tbl = load_class_diagnostic_ions(cfg) or {}
        classes = json.loads(json.dumps(tbl.get("classes", {})))  # deep copy
        for e in classes.get("PC", {}).get("positive", []):
            if e.get("kind") == "ion" and abs(e.get("value", 0) - 184.0733) < 1e-4:
                e["value"] = 184.05
        cfg["model"]["_diag_table"] = classes
    model = build_model(cfg, len(vocab), vocab.pad_id,
                        len(meta["adducts"]), len(meta["polarity"])).to(DEVICE)
    ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))
    seen_sets = load_seen_sets(proc / "train")
    ds = LipidSpectraDataset(proc / split, vocab, augment=None,
                             max_tokens=cfg["data"]["max_tokens"])
    lim = int(os.environ.get("PRUNE_LIMIT", "0"))
    if lim:
        ds = Subset(ds, list(range(min(lim, ds.n))))
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                        num_workers=2, collate_fn=partial(collate, pad_id=vocab.pad_id))
    legends = (meta["adducts"], meta["label_source"], meta["polarity"])
    return cfg, vocab, masks, mass_model, seen_sets, loader, model, legends


def patch_pc_center(model):
    """Move the D3 PC positive 184.05 diag-ion feature -> 184.0733 (canonical
    phosphocholine). The checkpoint pins diag_fp.center in its state_dict, so this
    post-load buffer patch is what actually takes effect at eval."""
    fp = getattr(model.encoder, "diag_fp", None)
    if fp is None:
        return 0
    is_nl = fp.is_nl.detach().cpu().numpy()
    pol = fp.polid.detach().cpu().numpy()
    cen = fp.center.detach().cpu().numpy()
    n = 0
    for i in range(len(cen)):
        if is_nl[i] == 0 and pol[i] == 1 and abs(cen[i] - 184.05) < 0.02:
            fp.center[i] = 184.0733; n += 1
    return n


def decode_eval(model, loader, vocab, masks, mass_model, legends, cfg, seen_sets):
    """Deployment-path decode over full val. Returns (report, per_row) where
    per_row[index] = (gold, pred, gold_class, pred_class, mass_ok)."""
    adduct_legend, ls_legend, polarity_legend = legends
    acc = MetricAccumulator(); per_row = {}
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        res = decode_batch(model, batch, vocab, masks, cfg, mass_model,
                           adduct_legend, polarity_legend, device=DEVICE,
                           enforce_sum=True, adduct_known=False)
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
            per_row[idxs[j]] = (gold, pred,
                                gold.lipid_class,
                                pred.lipid_class if pred is not None else None,
                                bool(r.get("mass_ok")))
    return acc.report(), per_row


def instrument(model, loader, vocab, masks, mass_model, legends, cfg, seen_sets):
    """Per-sample class-prune instrumentation through the deployment adduct path
    (single mode): feasible_class_ids on the SAME MassCtx the decode builds, plus
    gold-class logit rank among all classes vs survivors."""
    adduct_legend, ls_legend, polarity_legend = legends
    assert cfg["decode"].get("adduct_mode", "single") == "single", \
        "instrumentation assumes deployment single-adduct mode"
    sp_seen = seen_sets[0]
    class_ids = np.where(masks.m_class)[0]
    n_classes = len(class_ids)
    out = []
    tol = cfg["decode"]["mass_ppm_tol"]
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        _set_adduct_in(batch, torch.zeros_like(batch["adduct"]))  # hide adduct (<unk>)
        with torch.no_grad():
            mem, mam = model.encode(batch)
            aprob = torch.softmax(model.adduct_head(mem[:, 0]), dim=-1).cpu().numpy()
            # class-step logits: greedy category, then class-token logits
            bos = torch.full((mem.shape[0], 1), vocab.bos_id, device=DEVICE)
            l0 = model.decoder(bos, mem, mam)[:, -1, :]
            cat = masked_argmax(l0, masks.m_cat)
            dec2 = torch.cat([bos, cat[:, None]], dim=1)
            l1 = model.decoder(dec2, mem, mam)[:, -1, :].cpu().numpy()
        aids = _prior_adduct_ids(batch, aprob, adduct_legend, polarity_legend)
        mcl = _build_mass_ctx(batch, aids, adduct_legend, mass_model, tol)
        tgt = batch["target"].cpu().tolist()
        gad = batch["adduct"].cpu().tolist()
        prec = batch["precursor_mz"].cpu().tolist()
        tolppm = cfg["decode"]["mass_ppm_tol"]
        for j in range(len(tgt)):
            gold = parse_tokens([vocab.tokens[i] for i in tgt[j] if i != vocab.pad_id])
            mc = mcl[j]
            rec = {"gold_class": gold.lipid_class,
                   "label_source": ls_legend[batch["label_source"][j].item()],
                   "sp_novel": repr(gold.species_key()) not in sp_seen,
                   "true_adduct": adduct_legend[gad[j]],
                   "infer_adduct": adduct_legend[int(aids[j])],
                   "miss_kind": None}
            if mc is None:
                rec.update(n_kept=n_classes, gold_kept=True, fallback=False,
                           gold_rank_all=None, gold_rank_surv=None)
            else:
                kept, pruned = feasible_class_ids(masks, mc)
                kept_set = set(kept)
                gid = vocab.stoi.get(gold.lipid_class)
                fallback = (len(kept) == 0)
                cl = l1[j]
                order = sorted(class_ids, key=lambda c: -cl[c])
                rank_all = (order.index(gid) + 1) if gid in class_ids else None
                surv = kept if (kept and not fallback) else list(class_ids)
                surv_order = sorted(surv, key=lambda c: -cl[c])
                rank_surv = (surv_order.index(gid) + 1) if gid in surv else None
                gold_kept = (fallback or gid in kept_set)
                rec.update(n_kept=(len(kept) if not fallback else n_classes),
                           gold_kept=gold_kept, fallback=fallback,
                           gold_rank_all=rank_all, gold_rank_surv=rank_surv)
                if not gold_kept:
                    # attribute the retention miss
                    p = float(prec[j])
                    def gppm(add):
                        if gold.lipid_class is None or gold.total_c is None:
                            return None        # no usable totals -> can't be mass-consistent
                        return _implied_ppm(mass_model, gold, add, p)
                    ppm_infer = gppm(mc.adduct)
                    ppm_true = gppm(adduct_legend[gad[j]])
                    fits = lambda x: x is not None and abs(x) <= tolppm
                    if fits(ppm_infer):
                        rec["miss_kind"] = "PRUNE_BUG"      # pruned despite fitting (should be 0)
                    elif fits(ppm_true):
                        rec["miss_kind"] = "ADDUCT_CASCADE"  # inferred adduct wrong
                    else:
                        rec["miss_kind"] = "BAD_GOLD_MASS"   # gold inconsistent under true adduct
            out.append(rec)
    return out


def masked_argmax(logits, mask_np):
    m = torch.from_numpy(mask_np).to(logits.device)
    return logits.masked_fill(~m, -1e9).argmax(dim=-1)


def fmt_report(name, rep):
    print(f"\n### {name}")
    print(f"  {'cohort':<20}{'n':>6}{'class':>8}{'species':>9}{'molec':>8}{'mass_ok':>9}")
    for g in COHORTS:
        if g in rep:
            r = rep[g]
            print(f"  {g:<20}{r['n']:>6}{r['class_acc']:>8.3f}{r['species_acc']:>9.3f}"
                  f"{r['molecular_acc']:>8.3f}{r['mass_ok']:>9.3f}")


def per_class_acc(per_row, gc, sp_novel_only=True, seen_sets=None):
    sp_seen = seen_sets[0]
    n = c = 0
    for gold, pred, gcl, pcl, _ in per_row.values():
        if gcl != gc:
            continue
        if sp_novel_only and repr(gold.species_key()) in sp_seen:
            continue
        n += 1; c += int(pcl == gc)
    return c, n


def main():
    # ---- v4-combo: prune A/B (D3 off) ----
    cfg, vocab, masks, mm, seen, loader, model, legends = setup(
        "configs/v4-combo.yaml", "runs/v4-combo/best.pt")
    print("=" * 70, "\nPRIMARY A/B on v4-combo (D3 off) — deployment adduct_mode =",
          cfg["decode"].get("adduct_mode", "single"))

    cfg["decode"]["mass_constrain_class"] = False
    repA, rowA = decode_eval(model, loader, vocab, masks, mm, legends, cfg, seen)
    cfg["decode"]["mass_constrain_class"] = True
    repB, rowB = decode_eval(model, loader, vocab, masks, mm, legends, cfg, seen)
    instr = instrument(model, loader, vocab, masks, mm, legends, cfg, seen)

    fmt_report("A  v4-combo baseline", repA)
    fmt_report("B  v4-combo + class-prune", repB)

    # CAR / PC class acc + confusion targets
    print("\n### CAR & PC class acc (curated/sp-novel)  A->B")
    for gc, bad in [("CAR", "FA"), ("PC", "SPB")]:
        ca, na = per_class_acc(rowA, gc, True, seen)
        cb, nb = per_class_acc(rowB, gc, True, seen)
        # confusion counts
        def conf(rows):
            k = 0
            for gold, pred, gcl, pcl, _ in rows.values():
                if gcl == gc and repr(gold.species_key()) not in seen[0] and pcl == bad:
                    k += 1
            return k
        print(f"  {gc:<4} n={na:<4} class A={ca/max(na,1):.3f} B={cb/max(nb,1):.3f}"
              f"   {gc}->{bad}: A={conf(rowA)}  B={conf(rowB)}")

    # A->B transitions (class correctness), curated/sp-novel
    w2c = c2w = 0
    for idx, (gold, _, gcl, pclA, _) in rowA.items():
        if repr(gold.species_key()) in seen[0] or gcl is None:
            continue
        pclB = rowB[idx][3]
        a_ok = (pclA == gcl); b_ok = (pclB == gcl)
        if (not a_ok) and b_ok: w2c += 1
        if a_ok and (not b_ok): c2w += 1
    print(f"\n### A->B class transitions (curated/sp-novel): base-wrong->prune-correct={w2c}  "
          f"base-correct->prune-wrong={c2w}")

    # new dominant confusion after prune (curated/sp-novel, B)
    newconf = Counter()
    for idx, (gold, _, gcl, pclB, _) in rowB.items():
        if repr(gold.species_key()) in seen[0] or gcl is None:
            continue
        if pclB != gcl:
            newconf[(gcl, pclB)] += 1
    print("### top curated/sp-novel confusions after prune (B):",
          [(f"{a}->{b}", k) for (a, b), k in newconf.most_common(8)])

    # instrumentation summary (curated/sp-novel + library/mol-novel)
    for cohort, filt in [("curated/sp-novel", lambda r: r["label_source"] == "curated" and r["sp_novel"]),
                         ("library", lambda r: r["label_source"] == "library")]:
        rows = [r for r in instr if filt(r)]
        if not rows:
            continue
        nk = [r["n_kept"] for r in rows]
        ret = np.mean([r["gold_kept"] for r in rows])
        fb = np.mean([r["fallback"] for r in rows])
        ra = [r["gold_rank_all"] for r in rows if r["gold_rank_all"]]
        rs = [r["gold_rank_surv"] for r in rows if r["gold_rank_surv"]]
        top1a = np.mean([r["gold_rank_all"] == 1 for r in rows if r["gold_rank_all"]])
        top1s = np.mean([r["gold_rank_surv"] == 1 for r in rows if r["gold_rank_surv"]])
        print(f"\n### prune instrumentation [{cohort}] n={len(rows)}")
        print(f"  gold-class retention={ret:.4f}  fallback rate={fb:.4f}")
        print(f"  #feasible classes left: mean={np.mean(nk):.1f} median={np.median(nk):.0f} (of {len(np.where(masks.m_class)[0])})")
        print(f"  gold-class rank  mean(all)={np.mean(ra):.2f} mean(surv)={np.mean(rs):.2f}"
              f"  top1(all)={top1a:.3f} top1(surv)={top1s:.3f}")
        miss = [r for r in rows if not r["gold_kept"]]
        if miss:
            kinds = Counter(r["miss_kind"] for r in miss)
            print(f"  retention misses n={len(miss)}: {dict(kinds)}"
                  f"   (PRUNE_BUG should be 0; BAD_GOLD_MASS/ADDUCT_CASCADE are not prune errors)")
            bug = [r for r in miss if r["miss_kind"] == "PRUNE_BUG"]
            for r in (bug or miss)[:10]:
                print(f"    [{r['miss_kind']}] gold={r['gold_class']:<6} "
                      f"infer_adduct={r['infer_adduct']:<10} true_adduct={r['true_adduct']}")

    # ---- v4-diag: isolated PC ion-center fix (C vs D) ----
    cfgd, vocd, mskd, mmd, seend, loadd, modeld, legd = setup(
        "configs/v4-diag.yaml", "runs/v4-diag/step_36000.pt")
    cfgd["decode"]["mass_constrain_class"] = False
    print("\n" + "=" * 70, "\nISOLATED PC ion-center fix on v4-diag (D3 on, prune off)")
    repC, _ = decode_eval(modeld, loadd, vocd, mskd, mmd, legd, cfgd, seend)
    npat = patch_pc_center(modeld)
    repD, _ = decode_eval(modeld, loadd, vocd, mskd, mmd, legd, cfgd, seend)
    print(f"(patched {npat} PC center buffer entr(y/ies) 184.05 -> 184.0733)")
    fmt_report("C  v4-diag baseline (PC 184.05)", repC)
    fmt_report("D  v4-diag + PC fix (184.0733)", repD)


if __name__ == "__main__":
    main()
