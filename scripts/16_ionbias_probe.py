"""Phase-1 GATE (no training): diagnostic ion-bias A/B for the CAR->FA / PC->SPB fix.

Confirms — BEFORE we train the class-prior head — that an ion-conditioned bias on the
class logit actually moves CAR off FA and PC off SPB, AND that it is the *ion* doing it
(not a generic logit nudge). Injects a hand-weighted bias at E_CLASS through the SAME
`class_logp` fusion path as decode.py (driven here by ion PRESENCE in the spectrum, not
by a head), so this probe exercises the exact mechanism the trained head will use.

Discipline (per plan):
  * delta is SELECTED on a TRAIN-derived split (val-select); the honest cohort
    (curated/sp-novel in val) is touched ONCE, at the end, for the final number.
  * CONTROLS: `shuffled` (apply CAR's trigger to PC and vice-versa) and `random`
    (fire on a random subset matched to the true ion's hit-rate). A real lever lifts
    CAR/PC ONLY under the true ion; both controls must stay flat.
  * DIAGNOSE before concluding: if the true bias is flat we DO NOT say "ion absent".
    We print ion hit-rate, gold-class rank at E_CLASS, the CAR-FA / PC-SPB logit
    margin, and the rescuable set (ion present AND margin<0) so the null is attributed
    to a mechanism (trigger / delta / rank / mask / beam) rather than the signal.

Runs the deployment single-adduct decode path (v4-combo, no class head).

  python scripts/16_ionbias_probe.py
  PROBE_LIMIT=2000 SELECT_LIMIT=4000 python scripts/16_ionbias_probe.py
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
from lipnovo.decode import (_beam_core, _finalize, _build_mass_ctx,
                            _prior_adduct_ids, _set_adduct_in)
from lipnovo.metrics import MetricAccumulator
from lipnovo.leakage import load_seen_sets

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COHORTS = ["all", "curated/sp-novel", "library/mol-novel"]

# Diagnostic ions (positive mode), from data_processed/class_diagnostic_ions.json.
CAR_ION = 85.03       # acylcarnitine C3H9NO2+ (freq 0.875, spec 0.988)
PC_ION = 184.0733     # phosphocholine headgroup (freq 0.827, spec 0.91)
ION_TOL_DA = 0.02
INT_FLOOR = 0.02      # min relative intensity (per-spectrum max-normalized)
POS_POLARITY = 1      # meta['polarity'] = ['unknown','positive','negative']
CONFUSER = {"CAR": "FA", "PC": "SPB"}


def setup(config, ckpt, split="val", limit_env="PROBE_LIMIT", class_filter=None,
          exclude_source=None):
    """class_filter: set of class NAMES (e.g. {'CAR','PC'}); exclude_source: a
    label_source NAME (e.g. 'curated'). Both are resolved against THIS split's own
    meta — class_id.npy is encoded per-split and the legends differ across splits."""
    cfg = load_config(config)
    cfg["decode"]["mass_constrain_sum"] = True
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    meta = json.loads((proc / split / "meta.json").read_text())
    model = build_model(cfg, len(vocab), vocab.pad_id,
                        len(meta["adducts"]), len(meta["polarity"])).to(DEVICE)
    ck = torch.load(ckpt, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model"]); model.eval()
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))
    ds = LipidSpectraDataset(proc / split, vocab, augment=None,
                             max_tokens=cfg["data"]["max_tokens"])
    keep = np.arange(ds.n)
    subset = False
    if class_filter is not None:                 # restrict to gold classes (delta-select)
        scls = meta["classes"]                   # THIS split's legend (per-split encoding!)
        want = {scls.index(c) for c in class_filter if c in scls}
        cid = np.asarray(np.load(proc / split / "class_id.npy"))
        mask = np.isin(cid, list(want))
        if exclude_source is not None:           # drop the honest cohort's source
            sid = meta["label_source"].index(exclude_source)
            lsrc = np.asarray(np.load(proc / split / "label_source.npy"))
            mask &= (lsrc != sid)
        keep = np.nonzero(mask)[0]; subset = True
    lim = int(os.environ.get(limit_env, "0"))
    if lim and len(keep) > lim:
        # deterministic representative subset (NOT range(): first val rows are 100% library)
        keep = np.array(sorted(int(i) for i in np.random.default_rng(0).permutation(keep)[:lim]))
        subset = True
    if subset:
        ds = Subset(ds, [int(i) for i in keep])
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                        num_workers=2, collate_fn=partial(collate, pad_id=vocab.pad_id))
    legends = (meta["adducts"], meta["label_source"], meta["polarity"])
    return cfg, vocab, masks, mass_model, loader, model, legends


# --------------------------------------------------------------------------- #
# ion presence + class_logp construction
# --------------------------------------------------------------------------- #
def _ion_present(batch, center, tol=ION_TOL_DA):
    """(B,) bool: a positive-mode peak within `tol` Da of `center`, above the
    per-spectrum max-normalized intensity floor."""
    mz = batch["mz"]                          # (B,P)
    inten = batch["intensity"]
    pad = batch["peak_mask"]                  # True = pad
    pol = batch["polarity"]
    mx = inten.masked_fill(pad, 0.0).amax(dim=1, keepdim=True).clamp_min(1e-9)
    rel = inten / mx
    hit = (~pad) & (mz - center).abs().le(tol) & rel.ge(INT_FLOOR)   # (B,P)
    present = hit.any(dim=1)
    if pol.dim() > 1:                         # (defensive) flatten any slot dim
        pol = pol.reshape(pol.shape[0], -1)[:, 0]
    return present & (pol == POS_POLARITY)


def build_ion_logp(batch, vocab, delta, mode, rng):
    """(B,V) bias tensor added at E_CLASS, or None for mode='none'/delta=0.

    mode: 'true' -> +delta on the correct class when its ion fires; 'shuffled' ->
    +delta on the WRONG class (CAR trigger -> PC, PC trigger -> CAR); 'random' ->
    +delta on the correct class on a random subset matched to that ion's hit-rate.
    """
    if mode == "none" or delta == 0:
        return None
    B, V = batch["mz"].shape[0], len(vocab)
    car_id, pc_id = vocab.stoi["CAR"], vocab.stoi["PC"]
    car_hit = _ion_present(batch, CAR_ION).cpu().numpy()
    pc_hit = _ion_present(batch, PC_ION).cpu().numpy()
    out = torch.zeros(B, V, device=DEVICE)
    if mode == "true":
        gain = [(car_hit, car_id), (pc_hit, pc_id)]
    elif mode == "shuffled":
        gain = [(car_hit, pc_id), (pc_hit, car_id)]     # wrong pairing
    elif mode == "random":
        # fire on a random subset matched to each ion's empirical hit-rate
        rc = rng.random(B) < (car_hit.mean() if B else 0.0)
        rp = rng.random(B) < (pc_hit.mean() if B else 0.0)
        gain = [(rc, car_id), (rp, pc_id)]
    else:
        raise ValueError(mode)
    for hit, cid in gain:
        rows = np.nonzero(hit)[0]
        if len(rows):
            out[torch.as_tensor(rows, device=DEVICE), cid] += float(delta)
    return out


# --------------------------------------------------------------------------- #
# deploy single-adduct decode with an injected class_logp (mirrors beam_search)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _decode_with_bias(model, batch, vocab, masks, cfg, mass_model, legends, ion_logp):
    adl, _ls, poll = legends
    _set_adduct_in(batch, torch.zeros_like(batch["adduct"]))   # adduct unknown -> hide
    model.eval()
    mem, mam = model.encode(batch)
    adduct_probs = None
    if getattr(model, "adduct_head", None) is not None:
        adduct_probs = torch.softmax(model.adduct_head(mem[:, 0]), dim=-1).cpu().numpy()
    mass_ctx_list = None
    if cfg["decode"].get("mass_constrain_sum") and mass_model is not None:
        aids = _prior_adduct_ids(batch, adduct_probs, adl, poll)
        mass_ctx_list = _build_mass_ctx(batch, aids, adl, mass_model,
                                        cfg["decode"]["mass_ppm_tol"])
    seqs, scores, finished, gap = _beam_core(
        model, mem, mam, vocab, masks, cfg, DEVICE, True,
        mass_ctx_list=mass_ctx_list, class_logp=ion_logp)
    return _finalize(seqs, scores, finished, gap, batch, vocab, cfg, mass_model,
                     adl, DEVICE, infer_adduct=True, adduct_probs=adduct_probs,
                     polarity_legend=poll)


def decode_eval(model, loader, vocab, masks, mass_model, legends, cfg,
                delta, mode, seen_sets=None, rng=None):
    """Returns (report, per_row) where per_row[idx]=(gold,pred,gcl,pcl,mass_ok)."""
    rng = rng or np.random.default_rng(0)
    _adl, ls_legend, _poll = legends
    acc = MetricAccumulator(); per_row = {}
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        ion_logp = build_ion_logp(batch, vocab, delta, mode, rng)
        res = _decode_with_bias(model, batch, vocab, masks, cfg, mass_model,
                                legends, ion_logp)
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


# --------------------------------------------------------------------------- #
# diagnostics: ion hit-rate, gold-class rank, CAR-FA / PC-SPB margin
# --------------------------------------------------------------------------- #
@torch.no_grad()
def diagnose(model, loader, vocab, masks, mass_model, legends, cfg, seen_sets,
             sp_novel_only=True):
    """Per CAR/PC gold row on the honest cohort: ion hit-rate, gold-class rank at
    E_CLASS among all classes, raw logit margin gold-vs-confuser, and the rescuable
    set (ion present AND margin<0) that a +delta bias could flip."""
    adl, ls_legend, poll = legends
    class_ids = np.where(masks.m_class)[0]
    sp_seen = seen_sets[0] if seen_sets else None
    ions = {"CAR": CAR_ION, "PC": PC_ION}
    stats = {c: dict(n=0, ion=0, rank1=0, ranks=[], margins=[], rescuable=0)
             for c in ions}
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        present = {c: _ion_present(batch, ions[c]).cpu().numpy() for c in ions}
        src = [ls_legend[s] for s in batch["label_source"].cpu().tolist()]
        _set_adduct_in(batch, torch.zeros_like(batch["adduct"]))
        mem, mam = model.encode(batch)
        bos = torch.full((mem.shape[0], 1), vocab.bos_id, device=DEVICE)
        l0 = model.decoder(bos, mem, mam)[:, -1, :]
        cat = l0.masked_fill(~torch.from_numpy(masks.m_cat).to(DEVICE), -1e9).argmax(-1)
        dec2 = torch.cat([bos, cat[:, None]], dim=1)
        l1 = model.decoder(dec2, mem, mam)[:, -1, :].cpu().numpy()      # class-step logits
        tgt = batch["target"].cpu().tolist()
        for j in range(len(tgt)):
            gold = parse_tokens([vocab.tokens[i] for i in tgt[j] if i != vocab.pad_id])
            gc = gold.lipid_class
            if gc not in ions or src[j] != "curated":      # honest cohort = curated source
                continue
            if sp_novel_only and sp_seen is not None and repr(gold.species_key()) in sp_seen:
                continue
            s = stats[gc]; s["n"] += 1
            ion_on = bool(present[gc][j]); s["ion"] += int(ion_on)
            gid = vocab.stoi.get(gc); cid = vocab.stoi.get(CONFUSER[gc])
            cl = l1[j]
            order = sorted(class_ids, key=lambda c: -cl[c])
            rank = order.index(gid) + 1 if gid in class_ids else None
            if rank:
                s["ranks"].append(rank); s["rank1"] += int(rank == 1)
            margin = float(cl[gid] - cl[cid])
            s["margins"].append(margin)
            if ion_on and margin < 0:
                s["rescuable"] += 1            # bias should flip these
    return stats


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def carpc_acc(per_row, sp_seen=None, sp_novel_only=False, source=None):
    """{class: (correct, n, conf_to_bad)} for CAR & PC.

    source: if set (e.g. 'curated'), restrict to that label_source so the breakdown
    matches the honest cohort (curated/sp-novel) — NOT all sources (which would mix
    in easy library CAR/PC rows and inflate the accuracy)."""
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


def fmt_carpc(tag, acc, sp_seen, sp_novel_only, source=None):
    print(f"  [{tag}] ", end="")
    for gc, (c, n, k) in carpc_acc(acc, sp_seen, sp_novel_only, source).items():
        print(f"{gc} n={n} acc={c/max(n,1):.3f} ->{CONFUSER[gc]}={k}  ", end="")
    print()


def main():
    cfg, vocab, masks, mm, val_loader, model, legends = setup(
        "configs/v4-combo.yaml", "runs/v4-combo/best.pt", split="val")
    proc = Path(cfg["data"]["processed_dir"])
    seen = load_seen_sets(proc / "train")
    sp_seen = seen[0] if seen else None

    print("=" * 72)
    print("PHASE-1 ion-bias GATE on v4-combo (no head). CAR ion 85.03 / PC ion 184.0733")
    print(f"device={DEVICE}  ion_tol={ION_TOL_DA}Da  int_floor={INT_FLOOR}")

    # ---- (1) SELECT delta on a held-out DEV split disjoint from the honest cohort ----
    # NOTE: a literal train slice is MEMORIZED (train CAR/PC acc ~1.0 at every delta =>
    # no selection signal). The correct dev set is held-out (val) AND disjoint from the
    # honest curated/sp-novel cohort: val NON-curated (library) CAR/PC rows (50 CAR +
    # 701 PC). delta only affects CAR/PC. curated/sp-novel stays pristine for reporting.
    print("\n--- dev-select: val library (non-curated) CAR/PC rows (delta select; NOT reported) ---")
    _cfg2, _v, _m, _mm, sel_loader, _model, _leg = setup(
        "configs/v4-combo.yaml", "runs/v4-combo/best.pt", split="val",
        limit_env="SELECT_LIMIT", class_filter={"CAR", "PC"},
        exclude_source="curated")
    best_delta, best_score = 0.0, -1.0
    for delta in (0.0, 1.0, 2.0, 4.0, 8.0):     # incl 0 to expose dev saturation
        _rep, row = decode_eval(model, sel_loader, vocab, masks, mm, legends, cfg,
                                delta, "none" if delta == 0 else "true")
        ap = carpc_acc(row)
        score = sum(c for c, _n, _k in ap.values()) / max(sum(n for _c, n, _k in ap.values()), 1)
        print(f"  delta={delta:>4}: ", end="")
        for gc, (c, n, k) in ap.items():
            print(f"{gc} {c}/{n}={c/max(n,1):.3f}  ", end="")
        print(f"| CAR+PC acc={score:.3f}")
        if score > best_score:
            best_score, best_delta = score, delta
    print(f"  -> selected delta*={best_delta} (val-select CAR+PC acc={best_score:.3f})")

    # ---- (2) HONEST cohort (curated/sp-novel): baseline vs delta* + CONTROLS ----
    print("\n--- HONEST eval on val (curated/sp-novel); reported ONCE ---")
    arms = [(0.0, "none", "baseline"), (best_delta, "true", "true-ion"),
            (best_delta, "shuffled", "CTRL-shuffled"), (best_delta, "random", "CTRL-random")]
    summary = {}
    for delta, mode, tag in arms:
        rep, row = decode_eval(model, val_loader, vocab, masks, mm, legends, cfg,
                               delta, mode, seen_sets=seen,
                               rng=np.random.default_rng(1))
        cur = rep.get("curated/sp-novel", {})
        lib = rep.get("library/mol-novel", {})
        ap = carpc_acc(row, sp_seen, sp_novel_only=True, source="curated")
        summary[tag] = (cur.get("class_acc", 0), ap)
        print(f"\n[{tag}] delta={delta} mode={mode}")
        print(f"  curated/sp-novel class={cur.get('class_acc',0):.3f} (n={cur.get('n',0)})"
              f"   library/mol-novel class={lib.get('class_acc',0):.3f}")
        fmt_carpc("curated/sp-novel CAR&PC", row, sp_seen, sp_novel_only=True, source="curated")

    # ion-specificity = true-ion vs the hit-rate-matched RANDOM control (NOT vs flat).
    # A non-informative +delta perturbs the model; the ion effect is true MINUS random.
    print("\n--- ion-specificity: true-ion vs matched-random control (the right test) ---")
    bt, at = summary["true-ion"]; br, ar = summary["CTRL-random"]; bb, _ = summary["baseline"]
    bs, asf = summary["CTRL-shuffled"]
    print(f"  curated class:  baseline={bb:.3f}  true={bt:.3f}  random={br:.3f}  "
          f"shuffled={bs:.3f}   true-random={bt-br:+.3f}")
    for gc in CONFUSER:
        ct, nt, _ = at[gc]; cr, nr, _ = ar[gc]
        acct = ct/max(nt,1); accr = cr/max(nr,1)
        print(f"  {gc}: true={acct:.3f} random={accr:.3f}  true-random={acct-accr:+.3f} (n={nt})")

    # ---- (3) DIAGNOSE: hit-rate / rank / margin / rescuable (gate interpretation) ----
    print("\n--- DIAGNOSE (curated/sp-novel CAR & PC) -- read BEFORE concluding ---")
    st = diagnose(model, val_loader, vocab, masks, mm, legends, cfg, seen,
                  sp_novel_only=True)
    for gc, s in st.items():
        n = max(s["n"], 1)
        ranks = s["ranks"] or [0]
        margins = s["margins"] or [0.0]
        print(f"  {gc}: n={s['n']}  ion_hit_rate={s['ion']/n:.3f}  "
              f"gold_rank1={s['rank1']/n:.3f} mean_rank={np.mean(ranks):.2f}  "
              f"margin(gold-{CONFUSER[gc]}) mean={np.mean(margins):+.2f} "
              f"frac_pos={np.mean([m>0 for m in margins]):.3f}  "
              f"rescuable(ion&margin<0)={s['rescuable']}")
    print("\nGATE: PASS if true-ion lifts CAR&PC class on curated/sp-novel AND both "
          "controls stay flat. If true-ion is FLAT, attribute via the diagnose line "
          "(low hit-rate=trigger; rank never 1=not considered; rescuable=0=nothing to "
          "flip) BEFORE calling it a data/signal problem.")


if __name__ == "__main__":
    main()
