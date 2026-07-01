"""v5 CAR->FA diagnostic (read-only): WHY does the model emit FA on curated CAR?

Runs on the grouped LOCKED-TEST curated-CAR rows for one checkpoint (CONFIG/CKPT env),
broken down by the cross-model error group (from the saved v5-D/v5-base test dumps):
both_ok / both_FA / D_fixed / base_fixed. Per row it captures:

  * ion strength: 85.03 & 144.11 relative intensity + signed ppm (not just presence);
  * E_CLASS (class step, since CAR/FA share category 'FA'): raw logit(CAR/FA), whether
    each is mass-FEASIBLE (grammar prune), POST-mask log-prob, CAR rank among feasible
    classes  -> "model scores CAR low" vs "constraint deleted CAR";
  * two survival signals: final predicted class, and whether a forced-CAR complete path
    exists at all;
  * Delta_path = S(best CAR complete path) - S(best FA complete path) via forced-class
    decode  -> class-step loss vs full-path-loses-to-FA vs no-legal-CAR-composition;
  * Delta_ion (v5-D only): E_CLASS CAR-FA margin with the per-peak feature ON vs zeroed
    -> direct evidence the model USES the ion.

Aggregated by ROW and by grouped-split COMPONENT.

  CONFIG=configs/v5-D-perpeak-noloss.yaml CKPT=runs/v5-D-perpeak-noloss/best.pt \
      python scripts/22_car_v5_trace.py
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
from lipnovo.model.grammar import GrammarMasks, load_class_chaincount, feasible_class_ids
from lipnovo.chem.lipid_mass import CompositionMassModel
from lipnovo.decode import (_build_mass_ctx, _prior_adduct_ids, _set_adduct_in,
                            _beam_core, beam_search)
from lipnovo.model.encoder import _additive_mask
from lipnovo.grouped_split import load_grouped_split, role_rows, test_comp_map

torch.set_grad_enabled(False)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NEG = -1e9
GROUPED = "data_processed/grouped_split.json"
CAR_IONS = (85.0284, 144.1019)


def setup():
    cfg = load_config(os.environ["CONFIG"])
    cfg["decode"]["mass_constrain_sum"] = True
    cfg["decode"]["class_prior_lambda"] = 0.0
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    meta = json.loads((proc / "train" / "meta.json").read_text())
    ck = torch.load(os.environ["CKPT"], map_location=DEV, weights_only=False)
    tc = ck.get("meta", {}).get("classes") or meta["classes"]
    cvids = None
    if cfg["model"].get("class_head") or cfg["model"].get("class_logits_source") in ("query", "sum"):
        cvids = torch.tensor([vocab.stoi[c] for c in tc], dtype=torch.long)
    model = build_model(cfg, len(vocab), vocab.pad_id, len(meta["adducts"]),
                        len(meta["polarity"]), n_classes=len(tc), class_vocab_ids=cvids).to(DEV)
    model.load_state_dict(ck["model"], strict=False)
    model.eval()
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mm = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                   cfg["data"].get("class_exact_mass_path"))
    return cfg, vocab, masks, mm, meta, model, proc


def ion_strength(mz, inten, precursor, centers=CAR_IONS, tol=0.05):
    """Per center: (rel_intensity, signed_ppm) of the best in-tolerance peak, else (0, nan)."""
    if inten.size == 0:
        return {c: (0.0, float("nan")) for c in centers}
    rel = inten / max(inten.max(), 1e-9)
    out = {}
    for c in centers:
        d = np.abs(mz - c)
        j = int(np.argmin(d)) if d.size else -1
        if j >= 0 and d[j] <= tol:
            out[c] = (float(rel[j]), float((mz[j] - c) / c * 1e6))
        else:
            out[c] = (0.0, float("nan"))
    return out


def _mem_and_ctx(model, batch, masks, mass_model, meta, cfg):
    """Deploy-path memory (adduct hidden) + per-sample mass ctx + feasible class split."""
    adl, poll = meta["adducts"], meta["polarity"]
    _set_adduct_in(batch, torch.zeros_like(batch["adduct"]))
    mem, key_pad = model.encoder(batch)
    mam = _additive_mask(key_pad)
    aprob = (torch.softmax(model.adduct_head(mem[:, 0]), -1).cpu().numpy()
             if getattr(model, "adduct_head", None) is not None else None)
    aids = _prior_adduct_ids(batch, aprob, adl, poll)
    mctx = _build_mass_ctx(batch, aids, adl, mass_model, cfg["decode"]["mass_ppm_tol"])
    return mem, mam, mctx


def eclass_probe(model, mem, mam, mctx, masks, vocab, cat_id, car_vid, fa_vid):
    """Teacher-force [BOS, cat=FA]; read the class-step distribution. Returns per-sample:
    raw logit CAR/FA, feasible CAR/FA (post mass-prune), post-mask logp CAR/FA, CAR rank."""
    B = mem.shape[0]
    pref = torch.tensor([[vocab.bos_id, cat_id]], device=DEV).expand(B, 2)
    logits = model.decoder(pref, mem, mam)[:, -1, :].float()      # (B, V)
    logp = torch.log_softmax(logits, dim=-1)
    class_ids = np.where(masks.m_class)[0]
    rows = []
    for b in range(B):
        kept, pruned = feasible_class_ids(masks, mctx[b]) if mctx[b] is not None else (list(class_ids), [])
        keptset = set(int(x) for x in kept)
        allowed = np.zeros(len(vocab), dtype=bool)
        allowed[list(keptset)] = True
        mlp = torch.where(torch.from_numpy(allowed).to(DEV), logp[b], torch.full_like(logp[b], NEG))
        car_ok = car_vid in keptset
        fa_ok = fa_vid in keptset
        # rank of CAR among feasible classes by post-mask logp
        feas_scores = sorted(((float(mlp[c]), int(c)) for c in keptset), reverse=True)
        rank = next((i + 1 for i, (_, c) in enumerate(feas_scores) if c == car_vid), None)
        rows.append(dict(
            logit_car=float(logits[b, car_vid]), logit_fa=float(logits[b, fa_vid]),
            car_feasible=car_ok, fa_feasible=fa_ok,
            postmask_lp_car=(float(mlp[car_vid]) if car_ok else float("nan")),
            postmask_lp_fa=(float(mlp[fa_vid]) if fa_ok else float("nan")),
            car_rank=rank, n_feasible=len(keptset)))
    return rows


def forced_path_score(model, mem, mam, mctx, masks, vocab, cfg, cat_id, class_vid):
    """Best COMPLETE-path normalized logprob for a forced (cat=FA, class=class_vid) decode.
    Returns (best_ll_norm or -inf, any_complete)."""
    B = mem.shape[0]
    fcat = np.full(B, cat_id, dtype=np.int64)
    fcls = np.full(B, class_vid, dtype=np.int64)
    seqs, scores, finished, _ = _beam_core(
        model, mem, mam, vocab, masks, cfg, DEV, True,
        mass_ctx_list=mctx, class_logp=None, force_cat_ids=fcat, force_class_ids=fcls)
    lengths = (seqs != vocab.pad_id).sum(-1).clamp(min=1).float()
    lln = (scores / lengths)                                       # (B, beam)
    out = []
    for b in range(B):
        fin = finished[b]
        if fin.any():
            best = float(lln[b][fin].max()); comp = True
        else:
            best = float(lln[b].max()); comp = False
        out.append((best, comp))
    return out


def main():
    cfg, vocab, masks, mm, meta, model, proc = setup()
    is_v5d = bool(cfg["model"].get("perpeak_diag_feats"))
    cat_id = vocab.stoi["FA"]                 # CAR & FA share category 'FA'
    car_vid, fa_vid = vocab.stoi["CAR"], vocab.stoi["FA"]
    gs = load_grouped_split(GROUPED)

    # cross-model error groups from the saved locked-test dumps
    D = {(r["split"], r["idx"]): r for r in json.loads(Path("runs/v5-D_test_v5eval.json").read_text())}
    Bd = {(r["split"], r["idx"]): r for r in json.loads(Path("runs/v5-base_test_v5eval.json").read_text())}

    def group_of(k):
        dok = D[k]["pred_class"] == "CAR"; bok = Bd[k]["pred_class"] == "CAR"
        return "both_ok" if dok and bok else "both_FA" if not dok and not bok \
            else "D_fixed" if dok else "base_fixed"

    # locked-test curated CAR rows, per origin split
    rows_by_split = {}
    for split in ("val", "test"):
        ridx = role_rows(gs, "test", split)
        comp = test_comp_map(gs, split)
        meta_s = json.loads((proc / split / "meta.json").read_text())
        cid = np.load(proc / split / "class_id.npy"); lsrc = np.load(proc / split / "label_source.npy")
        cari = meta_s["classes"].index("CAR"); curi = meta_s["label_source"].index("curated")
        want = [int(i) for i in ridx if cid[i] == cari and lsrc[i] == curi]
        rows_by_split[split] = (want, comp)

    recs = []
    for split, (want, comp) in rows_by_split.items():
        if not want:
            continue
        ds = Subset(LipidSpectraDataset(proc / split, vocab, augment=None,
                                        max_tokens=cfg["data"]["max_tokens"]), want)
        dl = DataLoader(ds, batch_size=32, shuffle=False,
                        collate_fn=partial(collate, pad_id=vocab.pad_id))
        for batch in dl:
            idxs = batch["index"].tolist()
            b = {k: v.to(DEV) for k, v in batch.items()}
            # ion strength (read-only, from this batch)
            mzb = b["mz"].cpu().numpy(); itb = b["intensity"].cpu().numpy()
            pad = b["peak_mask"].cpu().numpy(); prec = b["precursor_mz"].cpu().numpy()
            # standard deployment decode (final pred)
            b1 = {k: v.clone() for k, v in b.items()}
            pred = beam_search(model, b1, vocab, masks, cfg, mm, meta["adducts"],
                               device=DEV, enforce_sum=True, infer_adduct=True,
                               polarity_legend=meta["polarity"])
            # E_CLASS + forced-path (feature ON)
            b2 = {k: v.clone() for k, v in b.items()}
            mem, mam, mctx = _mem_and_ctx(model, b2, masks, mm, meta, cfg)
            ec_on = eclass_probe(model, mem, mam, mctx, masks, vocab, cat_id, car_vid, fa_vid)
            car_path = forced_path_score(model, mem, mam, mctx, masks, vocab, cfg, cat_id, car_vid)
            fa_path = forced_path_score(model, mem, mam, mctx, masks, vocab, cfg, cat_id, fa_vid)
            # feature-OFF control (v5-D only): zero the per-peak projection, re-encode
            ec_off = None
            if is_v5d and getattr(model.encoder, "perpeak_diag", None) is not None:
                pw = model.encoder.perpeak_diag.proj.weight.data.clone()
                pb = model.encoder.perpeak_diag.proj.bias.data.clone()
                model.encoder.perpeak_diag.proj.weight.data.zero_()
                model.encoder.perpeak_diag.proj.bias.data.zero_()
                b3 = {k: v.clone() for k, v in b.items()}
                mem0, mam0, mctx0 = _mem_and_ctx(model, b3, masks, mm, meta, cfg)
                ec_off = eclass_probe(model, mem0, mam0, mctx0, masks, vocab, cat_id, car_vid, fa_vid)
                model.encoder.perpeak_diag.proj.weight.data.copy_(pw)
                model.encoder.perpeak_diag.proj.bias.data.copy_(pb)
            for j, ridx in enumerate(idxs):
                k = (split, int(ridx))
                m = (mzb[j][~pad[j]]).astype(np.float64)
                it = (itb[j][~pad[j]]).astype(np.float64)
                ions = ion_strength(m, it, prec[j])
                rec = dict(key=k, group=group_of(k), comp=f"{split}:{comp.get(int(ridx), -int(ridx))}",
                           pred=pred[j]["comp"].lipid_class if pred[j]["comp"] else None,
                           ion85=ions[CAR_IONS[0]], ion144=ions[CAR_IONS[1]],
                           ec=ec_on[j], car_path=car_path[j], fa_path=fa_path[j])
                if ec_off is not None:
                    rec["ec_off"] = ec_off[j]
                recs.append(rec)
    report(recs, is_v5d)


def _mean(xs):
    xs = [x for x in xs if x == x]  # drop nan
    return float(np.mean(xs)) if xs else float("nan")


def report(recs, is_v5d):
    name = Path(os.environ["CKPT"]).parent.name
    print(f"\n================ CAR->FA TRACE  [{name}]  (is_v5d={is_v5d}) ================")
    groups = ("both_FA", "D_fixed", "both_ok", "base_fixed")
    for g in groups:
        rs = [r for r in recs if r["group"] == g]
        if not rs:
            continue
        ncomp = len({r["comp"] for r in rs})
        # E_CLASS margin (post-mask logp CAR - FA)
        marg = [r["ec"]["postmask_lp_car"] - r["ec"]["postmask_lp_fa"] for r in rs]
        car_feas = sum(r["ec"]["car_feasible"] for r in rs)
        car_masked = sum((not r["ec"]["car_feasible"]) for r in rs)
        rank1 = sum(r["ec"]["car_rank"] == 1 for r in rs if r["ec"]["car_rank"])
        dpath = [r["car_path"][0] - r["fa_path"][0] for r in rs]
        car_complete = sum(r["car_path"][1] for r in rs)
        i85 = [r["ion85"][0] for r in rs]; i144 = [r["ion144"][0] for r in rs]
        print(f"\n-- {g}: {len(rs)} rows / {ncomp} components --")
        print(f"   ion 85.03 rel-int mean={_mean(i85):.3f} (present {sum(x>0 for x in i85)}/{len(rs)})"
              f"  144.11 mean={_mean(i144):.3f}")
        print(f"   E_CLASS: CAR feasible {car_feas}/{len(rs)} (masked {car_masked}); "
              f"CAR rank==1: {rank1}/{len(rs)}")
        print(f"   E_CLASS post-mask logp(CAR)-logp(FA): median={np.nanmedian(marg):+.3f} "
              f"mean={_mean(marg):+.3f}  (>0 => CAR wins class step)")
        print(f"   Delta_path S(CAR)-S(FA): median={np.nanmedian(dpath):+.3f} mean={_mean(dpath):+.3f}; "
              f"CAR forms complete path {car_complete}/{len(rs)}  (>=0 => CAR path scores >= FA)")
        if is_v5d and rs and "ec_off" in rs[0]:
            d_ion = [(r["ec"]["postmask_lp_car"] - r["ec"]["postmask_lp_fa"])
                     - (r["ec_off"]["postmask_lp_car"] - r["ec_off"]["postmask_lp_fa"])
                     for r in rs if "ec_off" in r]
            print(f"   Delta_ion (margin on-off): median={np.nanmedian(d_ion):+.3f} mean={_mean(d_ion):+.3f}"
                  f"  (>0 => per-peak feature pushes toward CAR)")


if __name__ == "__main__":
    main()
