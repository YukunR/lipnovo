"""Stage 0 (read-only): trace WHERE and HOW the CAR / gold-prefix hypothesis dies in
beam search, on CAR curated/sp-novel rows. Distinguishes:
  * first death STEP (category / class / modifier-or-SUM / C / DB / Ox / chains / EOS), and
  * death MODE: 'masked' (the needed token was forbidden by grammar/mass mask => fix the
    CONSTRAINT) vs 'outscored' (legal but dropped by beam top-k => fix the SCORING).

Replicates the deployment beam core (grammar + A1 mass <SUM> + class prune + class-prior
fusion) with per-step gold-prefix instrumentation. No training, no writes.

  CONFIG=configs/v4-class-ion.yaml CKPT=runs/v4-class-ion/last.pt \
      LAM=1.0 BEAM=5 python scripts/18_car_beam_trace.py
"""
from __future__ import annotations
import os, sys, json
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
from lipnovo.model.grammar import (GrammarMasks, load_class_chaincount, new_state,
                                    feasible_class_ids, E_CLASS)
from lipnovo.chem.lipid_mass import CompositionMassModel
from lipnovo.decode import _build_mass_ctx, _prior_adduct_ids, _set_adduct_in
from lipnovo.leakage import load_seen_sets

torch.set_grad_enabled(False)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NEG = -1e9
GROUPED = bool(int(os.environ.get("GROUPED", "0")))   # class-diverse beam (keep >=1 per class)
# grammar stage id -> readable name (token POSITION after BOS maps to the stage that
# PRODUCED that token); we label by the gold token's role instead, which is clearer.


def setup():
    cfg = load_config(os.environ.get("CONFIG", "configs/v4-class-ion.yaml"))
    cfg["decode"]["mass_constrain_sum"] = True
    cfg["decode"]["mass_constrain_class"] = True
    cfg["decode"]["class_prior_lambda"] = float(os.environ.get("LAM", "1.0"))
    cfg["decode"]["beam_size"] = int(os.environ.get("BEAM", "5"))
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    meta = json.loads((proc / "val" / "meta.json").read_text())
    ck = torch.load(os.environ.get("CKPT", "runs/v4-class-ion/last.pt"),
                    map_location=DEV, weights_only=False)
    tc = ck["meta"]["classes"]
    cvids = torch.tensor([vocab.stoi[c] for c in tc], dtype=torch.long)
    model = build_model(cfg, len(vocab), vocab.pad_id, len(meta["adducts"]),
                        len(meta["polarity"]), n_classes=len(tc),
                        class_vocab_ids=cvids).to(DEV)
    model.load_state_dict(ck["model"], strict=False); model.eval()
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mm = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                   cfg["data"].get("class_exact_mass_path"))
    seen = load_seen_sets(proc / "train")
    return cfg, vocab, masks, mm, meta, model, seen, proc


def class_logp_for(model, mem, batch, vocab, lam, device):
    """(B,V) lambda*log_softmax(class head) scattered to class vocab ids, or None."""
    if lam == 0.0 or getattr(model, "class_head", None) is None:
        return None
    cl = model.class_logits_decode(mem, batch).float()
    lp = torch.log_softmax(cl, dim=-1)
    out = torch.zeros(mem.shape[0], len(vocab), device=device)
    out[:, model.class_vocab_ids.to(device)] = lam * lp
    return out


def role_of(vocab, tok_id):
    t = vocab.tokens[tok_id]
    if t in vocab.role_category: return "category"
    if t in vocab.role_class:    return "class"
    if t in vocab.role_modifier: return "modifier"
    if t == "<SUM>":             return "SUM"
    if t == "<CHAIN>":           return "CHAIN"
    if t == "<EOS>":             return "EOS"
    if t in vocab.role_int:      return "int(C/DB/Ox)"
    return t


@torch.no_grad()
def trace_batch(model, batch, vocab, masks, cfg, mass_model, meta):
    """Beam decode with per-sample gold-prefix tracing. Returns per-sample dict:
    {survived, death_pos, death_role, death_mode}."""
    dcfg = cfg["decode"]; beam = dcfg["beam_size"]; max_len = dcfg["max_len"]
    lam = float(dcfg.get("class_prior_lambda", 0.0))
    adl, poll = meta["adducts"], meta["polarity"]
    gold = [[i for i in row if i != vocab.pad_id] for row in batch["target"].cpu().tolist()]

    # adduct-unknown deploy path: hide adduct, infer for mass ctx
    true_ad = batch["adduct"].clone()
    _set_adduct_in(batch, torch.zeros_like(true_ad))
    mem, key_pad = model.encoder(batch)
    from lipnovo.model.encoder import _additive_mask
    mem_add_mask = _additive_mask(key_pad)
    aprob = (torch.softmax(model.adduct_head(mem[:, 0]), -1).cpu().numpy()
             if getattr(model, "adduct_head", None) is not None else None)
    aids = _prior_adduct_ids(batch, aprob, adl, poll)
    mass_ctx_list = _build_mass_ctx(batch, aids, adl, mass_model, dcfg["mass_ppm_tol"])
    class_logp = class_logp_for(model, mem, batch, vocab, lam, DEV)

    B = mem.shape[0]; V = len(vocab); d = mem.shape[-1]; M = mem.shape[1]
    mem_e = mem.unsqueeze(1).expand(B, beam, M, d).reshape(B * beam, M, d)
    mam_e = mem_add_mask.unsqueeze(1).expand(B, beam, 1, 1, M).reshape(B * beam, 1, 1, M)
    seqs = torch.full((B, beam, max_len + 1), vocab.pad_id, dtype=torch.long, device=DEV)
    seqs[:, :, 0] = vocab.bos_id
    scores = torch.full((B, beam), NEG, device=DEV); scores[:, 0] = 0.0
    finished = torch.zeros(B, beam, dtype=torch.bool, device=DEV)
    states = [[new_state(masks, True, mass_ctx_list[b]) for _ in range(beam)] for b in range(B)]
    feas_cache: dict = {}
    out = [dict(survived=False, death_pos=None, death_role=None, death_mode=None,
                death_margin=float("nan"), death_winners=Counter(),
                car_class_survives=False) for _ in range(B)]
    gold_alive_prev = [True] * B          # BOS matches empty prefix
    allow_np = np.zeros((B * beam, V), dtype=bool)

    def gold_parents(b, t):
        """beam idxs whose seq[1:t+1] == gold[b][:t] (prefix of length t)."""
        g = gold[b]
        ks = []
        for k in range(beam):
            if scores[b, k].item() <= NEG / 2:  # dead slot
                continue
            pref = seqs[b, k, 1:t + 1].cpu().tolist()
            if pref == g[:t]:
                ks.append(k)
        return ks

    for t in range(max_len):
        dec_in = seqs[:, :, : t + 1].reshape(B * beam, t + 1)
        logits = model.decoder(dec_in, mem_e, mam_e)[:, -1, :]
        logp = torch.log_softmax(logits, dim=-1)
        allow_np[:] = False
        cls_rows = []
        for b in range(B):
            for k in range(beam):
                idx = b * beam + k
                if finished[b, k]:
                    allow_np[idx, vocab.pad_id] = True
                else:
                    st = states[b][k]
                    allow_np[idx] = st.allowed()
                    if st.stage == E_CLASS and st.mass_ctx is not None:
                        cached = feas_cache.get(id(st.mass_ctx))
                        if cached is None:
                            cached = feasible_class_ids(masks, st.mass_ctx)
                            feas_cache[id(st.mass_ctx)] = cached
                        kept, pruned = cached
                        if kept and pruned:
                            allow_np[idx, pruned] = False
                    if class_logp is not None and st.stage == E_CLASS:
                        cls_rows.append((idx, b))
        allow_buf = torch.from_numpy(allow_np).to(DEV)
        masked_logp = torch.where(allow_buf, logp, torch.full_like(logp, NEG))
        if cls_rows:
            for idx, b in cls_rows:
                masked_logp[idx] = masked_logp[idx] + class_logp[b]
        masked_logp = masked_logp.view(B, beam, V)
        pad_row = torch.full_like(masked_logp, NEG); pad_row[:, :, vocab.pad_id] = 0.0
        masked_logp = torch.where(finished.unsqueeze(-1), pad_row, masked_logp)

        # --- record death BEFORE committing topk: classify the gold token at this step ---
        gold_tok = [g[t] if t < len(g) else None for g in gold]
        parents = [gold_parents(b, t) if (gold_alive_prev[b] and gold_tok[b] is not None) else []
                   for b in range(B)]

        cand = scores.unsqueeze(-1) + masked_logp                # (B, beam, V)
        flat = cand.view(B, beam * V)
        if GROUPED:
            # class-diverse beam: keep the best partial PER CLASS so FA's broad
            # composition subtree cannot evict the lone CAR hypothesis. Group key:
            # t=0 by category token, t=1 by the class token being chosen, t>=2 by the
            # parent beam's already-committed class. Best-per-group first, then fill by score.
            top_scores = torch.empty(B, beam, device=DEV)
            top_idx = torch.empty(B, beam, dtype=torch.long, device=DEV)
            fl = flat.detach().cpu().numpy()
            seqs_cpu = seqs.detach().cpu().numpy()
            for b in range(B):
                order = np.argsort(-fl[b])
                sel, seen = [], set()
                for c in order:
                    if len(sel) >= beam:
                        break
                    k = int(c) // V; tk = int(c) % V
                    if t == 0:
                        g = ("cat", tk)
                    elif t == 1:
                        g = ("cls", tk)
                    else:
                        g = ("cls", int(seqs_cpu[b, k, 2]))
                    if g not in seen:
                        seen.add(g); sel.append(int(c))
                for c in order:
                    if len(sel) >= beam:
                        break
                    if int(c) not in sel:
                        sel.append(int(c))
                sel_t = torch.tensor(sel[:beam], device=DEV)
                top_idx[b] = sel_t; top_scores[b] = flat[b, sel_t]
        else:
            top_scores, top_idx = flat.topk(beam, dim=-1)
        beam_src = top_idx // V; tok = top_idx % V
        new_seqs = torch.full_like(seqs, vocab.pad_id)
        b_idx = torch.arange(B, device=DEV)[:, None].expand(B, beam)
        new_seqs[:, :, : t + 1] = seqs[b_idx, beam_src, : t + 1]
        new_seqs[:, :, t + 1] = tok
        new_finished = finished[b_idx, beam_src] | (tok == vocab.eos_id)

        # gold alive now?
        for b in range(B):
            g = gold[b]
            if out[b]["death_pos"] is not None or t >= len(g):
                continue
            alive_now = False
            for k in range(beam):
                if new_seqs[b, k, 1:t + 2].cpu().tolist() == g[:t + 1]:
                    alive_now = True; break
            if gold_alive_prev[b] and not alive_now:
                # gold died at this step producing token g[t]
                gt = gold_tok[b]
                allowed_any = any(bool(allow_np[b * beam + k, gt]) for k in parents[b])
                out[b]["death_pos"] = t
                out[b]["death_role"] = role_of(vocab, gt)
                out[b]["death_mode"] = "outscored" if allowed_any else "masked"
                # WHO out-scored gold: the gold extension's score vs the surviving cutoff,
                # and the class of every surviving beam at this step.
                if parents[b]:
                    gold_ext = max(float(scores[b, k] + masked_logp[b, k, gt]) for k in parents[b])
                else:
                    gold_ext = float("nan")
                cutoff = float(top_scores[b, -1])
                out[b]["death_margin"] = gold_ext - cutoff   # <0 => gold below the beam cutoff
                winners = Counter()
                car_survives = False
                for k in range(beam):
                    if t + 1 >= 2:
                        ctok = int(new_seqs[b, k, 2])
                        cstr = vocab.tokens[ctok]
                        if cstr in vocab.role_class:
                            winners[cstr] += 1
                            if cstr == "CAR":
                                car_survives = True
                out[b]["death_winners"] = winners
                out[b]["car_class_survives"] = car_survives
            gold_alive_prev[b] = alive_now
            if alive_now and t + 1 == len(g):
                out[b]["survived"] = True

        # advance states
        src_cpu = beam_src.tolist(); tok_cpu = tok.tolist(); fin_cpu = finished.tolist()
        new_states = [[None] * beam for _ in range(B)]
        for b in range(B):
            for k in range(beam):
                src = src_cpu[b][k]; st = states[b][src].clone()
                if not fin_cpu[b][src]:
                    st.step(tok_cpu[b][k])
                new_states[b][k] = st
        seqs, states, finished, scores = new_seqs, new_states, new_finished, top_scores
        if bool(finished.all()):
            break
    return out


def main():
    cfg, vocab, masks, mm, meta, model, seen, proc = setup()
    sp_seen = seen[0]
    cid = np.asarray(np.load(proc / "val" / "class_id.npy"))
    lsrc = np.asarray(np.load(proc / "val" / "label_source.npy"))
    CARi = meta["classes"].index("CAR"); cur = meta["label_source"].index("curated")
    rows = np.nonzero((cid == CARi) & (lsrc == cur))[0]
    ds = Subset(LipidSpectraDataset(proc / "val", vocab, augment=None,
                                    max_tokens=cfg["data"]["max_tokens"]),
                [int(i) for i in rows])
    dl = DataLoader(ds, batch_size=32, shuffle=False,
                    collate_fn=partial(collate, pad_id=vocab.pad_id))
    print(f"Stage-0 CAR beam trace | ckpt={os.environ.get('CKPT','runs/v4-class-ion/last.pt')} "
          f"lambda={cfg['decode']['class_prior_lambda']} beam={cfg['decode']['beam_size']}")
    survived = 0; n = 0; deaths = Counter(); modes = Counter(); role_mode = Counter()
    winner_at_comp = Counter()           # who wins when gold dies at SUM/int
    car_survives_comp = 0; comp_deaths = 0; margins = []
    for b in dl:
        b = {k: v.to(DEV) for k, v in b.items()}
        gold = [[i for i in row if i != vocab.pad_id] for row in b["target"].cpu().tolist()]
        keep = [j for j in range(len(gold))
                if repr(parse_tokens([vocab.tokens[i] for i in gold[j]]).species_key()) not in sp_seen]
        tr = trace_batch(model, b, vocab, masks, cfg, mm, meta)
        for j in keep:
            n += 1; r = tr[j]
            if r["survived"]:
                survived += 1
            else:
                deaths[r["death_role"]] += 1
                modes[r["death_mode"]] += 1
                role_mode[(r["death_role"], r["death_mode"])] += 1
                if r["death_role"] in ("SUM", "int(C/DB/Ox)", "modifier"):
                    comp_deaths += 1
                    winner_at_comp.update(r["death_winners"])
                    car_survives_comp += int(r["car_class_survives"])
                    if r["death_margin"] == r["death_margin"]:  # not nan
                        margins.append(r["death_margin"])
    print(f"\n  n={n}  gold-prefix survived to EOS (=class-correct path kept) = {survived} ({survived/n:.3f})")
    print(f"  gold died = {n-survived}")
    print(f"  death by ROLE (grammar stage): {dict(deaths)}")
    print(f"  death by MODE: {dict(modes)}  (masked=>fix CONSTRAINT, outscored=>fix SCORING)")
    print(f"  death by (role, mode): {dict(role_mode)}")
    print(f"\n  -- when gold dies at COMPOSITION (SUM/modifier/int), n={comp_deaths} --")
    print(f"  surviving-beam CLASS at death (who out-scored gold CAR): {dict(winner_at_comp.most_common())}")
    print(f"  a CAR-class beam STILL survives at death: {car_survives_comp}/{comp_deaths} "
          f"(if high => class kept, only composition lost; if low => CAR hypothesis gone)")
    if margins:
        a = np.array(margins)
        print(f"  gold-extension score vs beam cutoff (margin, <0 = below cutoff): "
              f"median={np.median(a):.3f} mean={np.mean(a):.3f} p90={np.percentile(a,90):.3f}")


if __name__ == "__main__":
    main()
