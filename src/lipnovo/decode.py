"""Grammar-constrained beam search with mass-consistency reranking.

Decodes one batch of spectra into lipid token sequences. Every candidate obeys
the grammar and sum-consistency (via :mod:`grammar`); final beams are optionally
re-scored by how well the implied precursor m/z matches the observed value
(:mod:`chem.lipid_mass`). Also returns per-prediction features used by the
confidence head.
"""

from __future__ import annotations

import numpy as np
import torch

from .data.vocab import Vocab
from .data.targets import parse_tokens
from .model.grammar import GrammarMasks, new_state
from .chem.lipid_mass import (CompositionMassModel, ppm_error, candidate_adducts,
                              ADDUCTS)

NEG = -1e9
EPS = 1e-9


@torch.no_grad()
def _beam_core(model, mem, mem_add_mask, vocab, masks, cfg, device, enforce_sum):
    """Grammar-constrained beam search over a precomputed encoder memory.
    Returns (seqs, scores, finished, top2_gap). Shared by single-mode and fused decode."""
    dcfg = cfg["decode"]
    beam = dcfg["beam_size"]
    max_len = dcfg["max_len"]
    B = mem.shape[0]
    V = len(vocab)

    d = mem.shape[-1]; M = mem.shape[1]
    mem_e = mem.unsqueeze(1).expand(B, beam, M, d).reshape(B * beam, M, d)
    mam_e = mem_add_mask.unsqueeze(1).expand(B, beam, 1, 1, M).reshape(B * beam, 1, 1, M)

    seqs = torch.full((B, beam, max_len + 1), vocab.pad_id, dtype=torch.long, device=device)
    seqs[:, :, 0] = vocab.bos_id
    scores = torch.full((B, beam), NEG, device=device)
    scores[:, 0] = 0.0
    finished = torch.zeros(B, beam, dtype=torch.bool, device=device)
    states = [[new_state(masks, enforce_sum) for _ in range(beam)] for _ in range(B)]
    top2_gap = torch.zeros(B, device=device)

    allow_np = np.zeros((B * beam, V), dtype=bool)   # reused CPU buffer

    for t in range(max_len):
        dec_in = seqs[:, :, : t + 1].reshape(B * beam, t + 1)
        logits = model.decoder(dec_in, mem_e, mam_e)[:, -1, :]   # (B*beam, V)
        logp = torch.log_softmax(logits, dim=-1)

        allow_np[:] = False
        for b in range(B):
            for k in range(beam):
                idx = b * beam + k
                if finished[b, k]:
                    allow_np[idx, vocab.pad_id] = True
                else:
                    allow_np[idx] = states[b][k].allowed()
        allow_buf = torch.from_numpy(allow_np).to(device)
        masked_logp = torch.where(allow_buf, logp, torch.full_like(logp, NEG))
        masked_logp = masked_logp.view(B, beam, V)

        pad_row = torch.full_like(masked_logp, NEG)
        pad_row[:, :, vocab.pad_id] = 0.0
        masked_logp = torch.where(finished.unsqueeze(-1), pad_row, masked_logp)

        cand = scores.unsqueeze(-1) + masked_logp                # (B, beam, V)
        flat = cand.view(B, beam * V)
        top_scores, top_idx = flat.topk(beam, dim=-1)
        beam_src = top_idx // V
        tok = top_idx % V

        if t == 0:
            fs = (scores[:, :1] + masked_logp[:, 0]).topk(2, dim=-1).values
            top2_gap = (fs[:, 0] - fs[:, 1]).clamp(min=0)

        new_seqs = torch.full_like(seqs, vocab.pad_id)
        b_idx = torch.arange(B, device=device)[:, None].expand(B, beam)
        new_seqs[:, :, : t + 1] = seqs[b_idx, beam_src, : t + 1]   # gather parents
        new_seqs[:, :, t + 1] = tok
        new_finished = finished[b_idx, beam_src] | (tok == vocab.eos_id)

        src_cpu = beam_src.tolist(); tok_cpu = tok.tolist(); fin_cpu = finished.tolist()
        new_states = [[None] * beam for _ in range(B)]
        for b in range(B):
            for k in range(beam):
                src = src_cpu[b][k]
                st = states[b][src].clone()
                if not fin_cpu[b][src]:
                    st.step(tok_cpu[b][k])
                new_states[b][k] = st
        seqs, states, finished, scores = new_seqs, new_states, new_finished, top_scores
        if bool(finished.all()):
            break
    return seqs, scores, finished, top2_gap


@torch.no_grad()
def beam_search(model, batch, vocab: Vocab, masks: GrammarMasks, cfg: dict,
                mass_model: CompositionMassModel | None = None,
                adduct_legend: list[str] | None = None,
                device=None, enforce_sum: bool = True,
                infer_adduct: bool = False,
                polarity_legend: list[str] | None = None):
    """Return a list (length B) of dicts with the top prediction and features.

    When ``infer_adduct`` is True the adduct is treated as unknown: for each
    candidate identity we pick the best adduct (consistent with the known
    polarity) by combining the adduct-head prior with precursor-mass consistency.
    Otherwise the adduct in ``batch["adduct"]`` is used (oracle / known adduct).
    """
    device = device or next(model.parameters()).device
    model.eval()
    mem, mem_add_mask = model.encode(batch)            # (B, M, d), (B,1,1,M)

    # adduct-head prior (computed from this encode; uses batch["adduct_in"])
    adduct_probs = None
    if infer_adduct and getattr(model, "adduct_head", None) is not None:
        adduct_probs = torch.softmax(model.adduct_head(mem[:, 0]), dim=-1).cpu().numpy()

    seqs, scores, finished, top2_gap = _beam_core(
        model, mem, mem_add_mask, vocab, masks, cfg, device, enforce_sum)
    return _finalize(seqs, scores, finished, top2_gap, batch, vocab, cfg,
                     mass_model, adduct_legend, device,
                     infer_adduct=infer_adduct, adduct_probs=adduct_probs,
                     polarity_legend=polarity_legend)


def _seq_tokens(ids, vocab):
    toks = []
    for i in ids[1:]:                       # skip BOS
        i = int(i)
        if i == vocab.pad_id:
            continue
        toks.append(vocab.tokens[i])
        if i == vocab.eos_id:
            break
    return toks


def _implied_ppm(mass_model, comp, adduct, prec_obs):
    """ppm error of a composition's implied precursor m/z under one adduct."""
    mz = mass_model.precursor_mz(
        comp.lipid_class, comp.total_c, comp.total_db or 0, comp.total_ox or 0,
        adduct, modifier=comp.modifier, n_chains=len(comp.chains),
        n_ether=comp.n_ether, n_plasm=comp.n_plasm)
    if mz is None or mz <= 0:
        return None
    return ppm_error(float(prec_obs), mz)


def _best_adduct(mass_model, comp, candidates, adduct_probs_b, legend_index,
                 prec_obs, dcfg):
    """Pick the adduct (from polarity-consistent candidates) best explaining the
    observed precursor m/z, combining the head prior with mass consistency.

    Returns ``(adduct, ppm, mass_ok, prob)`` or ``None`` if nothing scores.
    """
    tol = dcfg["mass_ppm_tol"]
    w_prior = dcfg.get("adduct_prior_weight", 1.0)
    pen = dcfg["mass_penalty"]
    best = None
    best_score = -1e30
    for a in candidates:
        ppm = _implied_ppm(mass_model, comp, a, prec_obs)
        if ppm is None:
            continue
        within = abs(ppm) <= tol
        prior = float(adduct_probs_b[legend_index[a]]) if (adduct_probs_b is not None
                 and a in legend_index) else 1.0 / max(len(candidates), 1)
        score = w_prior * np.log(prior + EPS) - (0.0 if within else pen) \
            - 0.001 * abs(ppm)            # tie-break toward smaller |ppm|
        if score > best_score:
            best_score = score
            best = (a, ppm, within, prior)
    return best


def _finalize(seqs, scores, finished, top2_gap, batch, vocab, cfg,
              mass_model, adduct_legend, device,
              infer_adduct=False, adduct_probs=None, polarity_legend=None):
    dcfg = cfg["decode"]
    B, beam = scores.shape
    results = []
    prec_obs = batch["precursor_mz"].detach().cpu().numpy()
    adduct_ids = batch["adduct"].detach().cpu().numpy()
    pol_ids = batch["polarity"].detach().cpu().numpy()
    legend_index = {a: i for i, a in enumerate(adduct_legend)} if adduct_legend else {}
    lengths = (seqs != vocab.pad_id).sum(-1).clamp(min=1).float()
    norm_scores = (scores / lengths).detach().cpu().numpy()
    raw_scores = scores.detach().cpu().numpy()

    for b in range(B):
        polarity = (polarity_legend[int(pol_ids[b])]
                    if polarity_legend is not None else None)
        cand_adducts = (candidate_adducts(polarity, adduct_legend)
                        if infer_adduct else None)
        cands = []
        for k in range(beam):
            toks = _seq_tokens(seqs[b, k].tolist(), vocab)
            comp = parse_tokens(toks)
            ll_norm = float(norm_scores[b, k])
            ppm = float("nan"); mass_ok = False
            adduct = None; adduct_prob = float("nan")
            usable = (mass_model is not None and comp.ok and comp.lipid_class
                      and comp.total_c is not None and np.isfinite(prec_obs[b]))
            if usable and infer_adduct and cand_adducts:
                pick = _best_adduct(mass_model, comp, cand_adducts,
                                    adduct_probs[b] if adduct_probs is not None else None,
                                    legend_index, prec_obs[b], dcfg)
                if pick is not None:
                    adduct, ppm, mass_ok, adduct_prob = pick
            elif usable and adduct_legend is not None:
                adduct = adduct_legend[int(adduct_ids[b])]
                p = _implied_ppm(mass_model, comp, adduct, prec_obs[b])
                if p is not None:
                    ppm = p; mass_ok = abs(ppm) <= dcfg["mass_ppm_tol"]
                if adduct_probs is not None and adduct in legend_index:
                    adduct_prob = float(adduct_probs[b, legend_index[adduct]])
            rerank = ll_norm
            if dcfg.get("mass_rerank") and np.isfinite(ppm) and not mass_ok:
                rerank = ll_norm - dcfg["mass_penalty"]
            cands.append({"tokens": toks, "comp": comp, "logprob_norm": ll_norm,
                          "logprob": float(raw_scores[b, k]), "ppm": ppm,
                          "mass_ok": mass_ok, "adduct": adduct,
                          "adduct_prob": adduct_prob, "rerank": rerank})
        cands.sort(key=lambda c: c["rerank"], reverse=True)
        best = cands[0]
        best["beam_gap"] = float(top2_gap[b]) if beam > 1 else 0.0
        best["n_peaks"] = int((~batch["peak_mask"][b]).sum())
        best["adduct_id"] = (legend_index.get(best["adduct"], 0)
                             if best["adduct"] else int(adduct_ids[b]))
        best["candidates"] = cands
        results.append(best)
    return results


def _set_adduct_in(batch, ids):
    batch["adduct_in"] = ids


@torch.no_grad()
def decode_fused(model, batch, vocab, masks, cfg, mass_model, adduct_legend,
                 device=None, enforce_sum=True):
    """Phase B PRIMARY dual-mode path: one co-attending forward over an S-slot batch
    (``mz`` shape (B,S,P) + ``slot_present``) → one structure per molecule. True
    per-slot adducts are fed to the encoder (known at eval); mass consistency is
    checked against each present slot, rewarding a candidate consistent with either
    mode. Returns the same per-prediction dict shape as ``beam_search``."""
    device = device or next(model.parameters()).device
    model.eval()
    batch["adduct_in"] = batch["adduct"]                       # (B,S) true adducts
    mem, mem_add_mask = model.encode(batch)
    seqs, scores, _finished, top2_gap = _beam_core(
        model, mem, mem_add_mask, vocab, masks, cfg, device, enforce_sum)

    dcfg = cfg["decode"]
    B, beam = scores.shape
    tol, pen = dcfg["mass_ppm_tol"], dcfg["mass_penalty"]
    prec = batch["precursor_mz"].detach().cpu().numpy()        # (B,S)
    add = batch["adduct"].detach().cpu().numpy()               # (B,S)
    present = batch["slot_present"].detach().cpu().numpy()      # (B,S)
    S = prec.shape[1]
    lengths = (seqs != vocab.pad_id).sum(-1).clamp(min=1).float()
    norm_scores = (scores / lengths).detach().cpu().numpy()
    raw_scores = scores.detach().cpu().numpy()

    results = []
    for b in range(B):
        cands = []
        for k in range(beam):
            toks = _seq_tokens(seqs[b, k].tolist(), vocab)
            comp = parse_tokens(toks)
            ll = float(norm_scores[b, k])
            best_ppm, mass_ok = float("nan"), False
            usable = (mass_model is not None and comp.ok and comp.lipid_class
                      and comp.total_c is not None)
            if usable:
                for s in range(S):
                    if not present[b, s] or not np.isfinite(prec[b, s]):
                        continue
                    a = adduct_legend[int(add[b, s])] if adduct_legend else None
                    p = _implied_ppm(mass_model, comp, a, prec[b, s])
                    if p is not None and (not np.isfinite(best_ppm) or abs(p) < abs(best_ppm)):
                        best_ppm = p
                mass_ok = np.isfinite(best_ppm) and abs(best_ppm) <= tol
            rerank = ll - (pen if (dcfg.get("mass_rerank") and np.isfinite(best_ppm)
                                   and not mass_ok) else 0.0)
            cands.append({"tokens": toks, "comp": comp, "logprob_norm": ll,
                          "logprob": float(raw_scores[b, k]), "ppm": best_ppm,
                          "mass_ok": mass_ok, "adduct": None,
                          "adduct_prob": float("nan"), "rerank": rerank})
        cands.sort(key=lambda c: c["rerank"], reverse=True)
        best = cands[0]
        best["beam_gap"] = float(top2_gap[b]) if beam > 1 else 0.0
        best["n_peaks"] = int((~batch["peak_mask"][b]).sum())
        best["adduct_id"] = int(add[b, 0])
        best["candidates"] = cands
        results.append(best)
    return results


def decode_batch(model, batch, vocab, masks, cfg, mass_model, adduct_legend,
                 polarity_legend, device=None, enforce_sum=True,
                 adduct_known=False):
    """Decode one batch, handling the adduct-known vs adduct-unknown settings.

    * ``adduct_known``: feed the true adduct to the encoder and score mass with it
      (oracle / when an upstream tool supplies the adduct).
    * unknown (default): hide the adduct (``<unk>``) from the encoder and infer it.
      ``decode.adduct_mode`` selects ``single`` (one decode, adduct inferred in
      finalize) or ``enumerate`` (re-decode conditioned on each candidate adduct).
    """
    dcfg = cfg["decode"]
    device = device or next(model.parameters()).device
    true_adduct = batch["adduct"]

    if adduct_known:
        _set_adduct_in(batch, true_adduct)
        return beam_search(model, batch, vocab, masks, cfg, mass_model,
                           adduct_legend, device=device, enforce_sum=enforce_sum,
                           infer_adduct=False, polarity_legend=polarity_legend)

    # adduct unknown -> hide it from the encoder
    unk = torch.zeros_like(true_adduct)
    if not dcfg.get("infer_adduct", True) or dcfg.get("adduct_mode", "single") == "single":
        _set_adduct_in(batch, unk)
        return beam_search(model, batch, vocab, masks, cfg, mass_model,
                           adduct_legend, device=device, enforce_sum=enforce_sum,
                           infer_adduct=dcfg.get("infer_adduct", True),
                           polarity_legend=polarity_legend)

    # enumerate: one decode per candidate adduct, then merge per sample
    return _enumerate_decode(model, batch, vocab, masks, cfg, mass_model,
                             adduct_legend, polarity_legend, device, enforce_sum, unk)


def _enumerate_decode(model, batch, vocab, masks, cfg, mass_model, adduct_legend,
                      polarity_legend, device, enforce_sum, unk):
    dcfg = cfg["decode"]
    B = unk.shape[0]
    pol_ids = batch["polarity"].detach().cpu().numpy()
    legend_index = {a: i for i, a in enumerate(adduct_legend)}
    w_prior = dcfg.get("adduct_prior_weight", 1.0)
    pen = dcfg["mass_penalty"]

    # head prior from a single <unk> encode
    _set_adduct_in(batch, unk)
    with torch.no_grad():
        mem, _ = model.encode(batch)
        prior = (torch.softmax(model.adduct_head(mem[:, 0]), dim=-1).cpu().numpy()
                 if getattr(model, "adduct_head", None) is not None else None)

    # decode once per non-<unk> adduct present in the legend
    per_adduct = {}
    for ai, a in enumerate(adduct_legend):
        if a not in ADDUCTS:
            continue
        _set_adduct_in(batch, torch.full_like(unk, ai))
        per_adduct[ai] = beam_search(
            model, batch, vocab, masks, cfg, mass_model, adduct_legend,
            device=device, enforce_sum=enforce_sum, infer_adduct=False,
            polarity_legend=polarity_legend)

    results = []
    for b in range(B):
        polarity = polarity_legend[int(pol_ids[b])] if polarity_legend is not None else None
        cands = candidate_adducts(polarity, adduct_legend)
        best = None; best_score = -1e30
        for a in cands:
            ai = legend_index.get(a)
            if ai not in per_adduct:
                continue
            res = per_adduct[ai][b]
            p = float(prior[b, ai]) if prior is not None else 1.0 / max(len(cands), 1)
            score = res["logprob_norm"] + w_prior * np.log(p + EPS) \
                - (0.0 if res["mass_ok"] else pen)
            if score > best_score:
                best_score = score
                best = dict(res); best["adduct"] = a; best["adduct_id"] = ai
                best["adduct_prob"] = p
        results.append(best if best is not None else per_adduct[next(iter(per_adduct))][b])
    return results
