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
from .model.grammar import (GrammarMasks, new_state, MassCtx, E_CLASS,
                            feasible_class_ids)
from .chem.lipid_mass import (CompositionMassModel, ppm_error, candidate_adducts,
                              neutral_mass_from_precursor, ADDUCTS)
from .chem.fragment_ions import frag_score

NEG = -1e9
EPS = 1e-9


@torch.no_grad()
def _beam_core(model, mem, mem_add_mask, vocab, masks, cfg, device, enforce_sum,
               mass_ctx_list=None, class_logp=None,
               force_cat_ids=None, force_class_ids=None):
    """Grammar-constrained beam search over a precomputed encoder memory.
    Returns (seqs, scores, finished, top2_gap). Shared by single-mode and fused decode.

    ``mass_ctx_list`` (A1): optional length-B list of per-sample ``MassCtx`` (or
    None entries) that hard-constrains the <SUM> integers to precursor-mass-
    consistent values. ``None`` => unconstrained (byte-identical to the legacy path).

    ``class_logp`` (class-prior fusion): optional ``(B, V)`` tensor =
    ``lambda * log_softmax(class_head_logits)`` scattered onto class-token vocab ids
    (0 elsewhere). Added to the masked log-probs of beams sitting at ``E_CLASS`` so
    the discriminative class head re-ranks the surviving (grammar-allowed, mass-kept)
    classes. ``None`` => never runs (byte-identical to the legacy path).
    """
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

    def _mc(b):
        return mass_ctx_list[b] if mass_ctx_list is not None else None

    def _fcat(b):
        return int(force_cat_ids[b]) if force_cat_ids is not None else None

    def _fcls(b):
        return int(force_class_ids[b]) if force_class_ids is not None else None
    states = [[new_state(masks, enforce_sum, _mc(b),
                         force_cat_id=_fcat(b), force_class_id=_fcls(b))
               for _ in range(beam)]
              for b in range(B)]
    top2_gap = torch.zeros(B, device=device)

    # A1 class-level mass prune (decode.mass_constrain_class): at E_CLASS, forbid
    # classes that are definitively mass-infeasible for the precursor+adduct. Off =>
    # this branch never runs (byte-identical). Cached by id(MassCtx) (shared across
    # a sample's beams). Fallback-safe: never prunes the whole class set.
    class_prune = bool(dcfg.get("mass_constrain_class"))
    feas_cache: dict = {}
    # class-diverse beam (keep >=1 beam per class) — prevents a broad high-prob class
    # subtree (e.g. FA) from evicting a rare class's lone hypothesis (e.g. CAR) during
    # composition. Off => standard global top-k (byte-identical).
    class_diverse = bool(dcfg.get("class_diverse_beam"))

    allow_np = np.zeros((B * beam, V), dtype=bool)   # reused CPU buffer

    for t in range(max_len):
        dec_in = seqs[:, :, : t + 1].reshape(B * beam, t + 1)
        logits = model.decoder(dec_in, mem_e, mam_e)[:, -1, :]   # (B*beam, V)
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
                    if class_prune and st.stage == E_CLASS and st.mass_ctx is not None:
                        cached = feas_cache.get(id(st.mass_ctx))
                        if cached is None:
                            cached = feasible_class_ids(masks, st.mass_ctx)
                            feas_cache[id(st.mass_ctx)] = cached
                        kept, pruned = cached
                        if kept and pruned:        # never prune to empty (fallback)
                            allow_np[idx, pruned] = False
                    if class_logp is not None and st.stage == E_CLASS:
                        cls_rows.append((idx, b))
        allow_buf = torch.from_numpy(allow_np).to(device)
        masked_logp = torch.where(allow_buf, logp, torch.full_like(logp, NEG))
        # class-prior fusion: add lambda*logP_class to E_CLASS beams AFTER masking, so
        # pruned/disallowed classes (already at NEG) can never be revived; the prior
        # only re-ranks the surviving, grammar-allowed classes (the CAR-vs-FA /
        # PC-vs-SPB tie-break, since those are same-mass and survive the prune).
        if cls_rows:
            for idx, b in cls_rows:
                masked_logp[idx] = masked_logp[idx] + class_logp[b]
        masked_logp = masked_logp.view(B, beam, V)

        pad_row = torch.full_like(masked_logp, NEG)
        pad_row[:, :, vocab.pad_id] = 0.0
        masked_logp = torch.where(finished.unsqueeze(-1), pad_row, masked_logp)

        cand = scores.unsqueeze(-1) + masked_logp                # (B, beam, V)
        flat = cand.view(B, beam * V)
        if class_diverse and t >= 1:                             # category step (t==0) uses plain top-k
            top_scores, top_idx = _class_diverse_topk(flat, seqs, t, beam, V)
        else:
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
def _sample_core(model, mem, mem_add_mask, vocab, masks, cfg, device, enforce_sum,
                 mass_ctx_list=None, group=6, temperature=1.0, max_len=None):
    """Sample ``group`` grammar-(and A1-)constrained rollouts per spectrum (GRPO).

    Twin of :func:`_beam_core` but multinomial-samples one token per step instead
    of beam top-k. Each of the ``B*group`` rollouts is an independent
    :class:`GrammarState` (the per-sample ``MassCtx`` is shared by reference across
    that sample's ``group`` states). Returns:

      seqs       (B, G, max_len+1) long  — BOS at 0, sampled tokens, PAD after EOS
      step_mask  (B, G, max_len, V) bool — the ``allowed()`` support applied at each
                 step (the masked-policy distribution; reused to recompute exact
                 log-probs WITH grad for the policy-gradient loss)
      finished   (B, G) bool
    """
    dcfg = cfg["decode"]
    max_len = max_len or dcfg["max_len"]
    B = mem.shape[0]; V = len(vocab); G = group
    N = B * G
    d = mem.shape[-1]; M = mem.shape[1]
    mem_e = mem.unsqueeze(1).expand(B, G, M, d).reshape(N, M, d)
    mam_e = mem_add_mask.unsqueeze(1).expand(B, G, 1, 1, M).reshape(N, 1, 1, M)

    seqs = torch.full((N, max_len + 1), vocab.pad_id, dtype=torch.long, device=device)
    seqs[:, 0] = vocab.bos_id
    finished = torch.zeros(N, dtype=torch.bool, device=device)
    step_mask = torch.zeros(N, max_len, V, dtype=torch.bool, device=device)

    def _mc(i):
        return mass_ctx_list[i // G] if mass_ctx_list is not None else None
    states = [new_state(masks, enforce_sum, _mc(i)) for i in range(N)]

    allow_np = np.zeros((N, V), dtype=bool)
    for t in range(max_len):
        dec_in = seqs[:, : t + 1]
        logits = model.decoder(dec_in, mem_e, mam_e)[:, -1, :]      # (N, V)
        allow_np[:] = False
        for i in range(N):
            if finished[i]:
                allow_np[i, vocab.pad_id] = True
            else:
                allow_np[i] = states[i].allowed()
        allow = torch.from_numpy(allow_np).to(device)
        step_mask[:, t, :] = allow
        masked = torch.where(allow, logits / temperature,
                             torch.full_like(logits, NEG))
        probs = torch.softmax(masked, dim=-1)
        tok = torch.multinomial(probs, 1).squeeze(1)               # (N,)
        tok = torch.where(finished, torch.full_like(tok, vocab.pad_id), tok)
        seqs[:, t + 1] = tok
        tok_cpu = tok.tolist(); fin_cpu = finished.tolist()
        for i in range(N):
            if not fin_cpu[i]:
                states[i].step(tok_cpu[i])
        finished = finished | (tok == vocab.eos_id)
        if bool(finished.all()):
            break
    return (seqs.view(B, G, max_len + 1),
            step_mask.view(B, G, max_len, V),
            finished.view(B, G))


CLASS_TOKEN_POS = 2          # seq layout: [BOS, category, class, ...]


def _class_diverse_topk(flat, seqs, t, beam, V):
    """Keep the best candidate of up to ``beam`` highest-scoring CLASS GROUPS, then fill
    the remaining slots by global score — so a rare class (e.g. CAR) is not evicted by a
    broad high-prob class subtree (e.g. FA) during composition. (When active classes
    exceed ``beam`` not every class can be kept; we keep the best of the top-``beam``
    groups, then fill by score.)

    Grouping: ``t==1`` (E_CLASS) by the class token being chosen; ``t>=2`` by the parent
    beam's already-committed class (seq position ``CLASS_TOKEN_POS``). The caller uses
    plain top-k at ``t==0`` (category) — grouping there is unnecessary.

    Only LEGAL candidates (finite, ``> NEG/2``) can win a slot; illegal (grammar/mass-
    masked) candidates rank strictly last, so they are chosen only to fill when a row has
    fewer than ``beam`` legal candidates — identical to plain top-k's fallback. Pure
    PyTorch (no per-step host sync); stable tie-break by candidate index.
    """
    B, N = flat.shape
    device = flat.device
    valid = torch.isfinite(flat) & (flat > NEG / 2)
    s = torch.where(valid, flat, torch.full_like(flat, float("-inf")))
    if t == 1:                                   # group by the class token being chosen
        gid = (torch.arange(N, device=device) % V).unsqueeze(0).expand(B, N)
    else:                                        # t>=2: group by parent's committed class
        assert seqs.shape[-1] > CLASS_TOKEN_POS
        committed = seqs[:, :, CLASS_TOKEN_POS]                       # (B, beam)
        gid = committed.unsqueeze(-1).expand(B, beam, V).reshape(B, N)
    gid = gid.clamp(0, V - 1).long()
    gmax = torch.full((B, V), float("-inf"), device=device)
    gmax.scatter_reduce_(1, gid, s, reduce="amax", include_self=True)
    is_best = valid & (s >= gmax.gather(1, gid))   # group-best valid candidates
    # priority key: group-best valid (0) < other valid (LARGE) < invalid (+inf); within a
    # tier, higher score first; ties broken stably by candidate index (argsort stable).
    LARGE = 1e12
    key = torch.where(is_best, torch.zeros_like(s), torch.full_like(s, LARGE)) + (-s)
    sel = torch.argsort(key, dim=1, stable=True)[:, :beam]
    return flat.gather(1, sel), sel


@torch.no_grad()
def beam_search(model, batch, vocab: Vocab, masks: GrammarMasks, cfg: dict,
                mass_model: CompositionMassModel | None = None,
                adduct_legend: list[str] | None = None,
                device=None, enforce_sum: bool = True,
                infer_adduct: bool = False,
                polarity_legend: list[str] | None = None,
                fixed_adduct_ids=None):
    """Return a list (length B) of dicts with the top prediction and features.

    When ``infer_adduct`` is True the adduct is treated as unknown: for each
    candidate identity we pick the best adduct (consistent with the known
    polarity) by combining the adduct-head prior with precursor-mass consistency.
    Otherwise the adduct in ``batch["adduct"]`` is used (oracle / known adduct).

    ``fixed_adduct_ids`` (A1): when ``decode.mass_constrain_sum`` is on and a single
    adduct hypothesis is fixed for this pass (adduct-known or enumerate mode), the
    <SUM> integers are hard-constrained to precursor-mass-consistent values.
    """
    device = device or next(model.parameters()).device
    model.eval()
    mem, mem_add_mask = model.encode(batch)            # (B, M, d), (B,1,1,M)

    # adduct-head prior (computed from this encode; uses batch["adduct_in"])
    adduct_probs = None
    if infer_adduct and getattr(model, "adduct_head", None) is not None:
        adduct_probs = torch.softmax(model.adduct_head(mem[:, 0]), dim=-1).cpu().numpy()

    class_logp = _class_prior_logp(model, mem, batch, vocab, cfg, device)

    mass_ctx_list = None
    if cfg["decode"].get("mass_constrain_sum") and mass_model is not None and adduct_legend is not None:
        # A1 needs a fixed adduct per sample to imply the neutral mass:
        #  * adduct-known / enumerate -> fixed_adduct_ids supplied by the caller;
        #  * single (deployable)      -> derive it from the adduct-head prior,
        #    restricted to the known polarity (1x cost, reuses this encode).
        aids = fixed_adduct_ids
        if aids is None and adduct_probs is not None and polarity_legend is not None:
            aids = _prior_adduct_ids(batch, adduct_probs, adduct_legend, polarity_legend)
        if aids is not None:
            mass_ctx_list = _build_mass_ctx(batch, aids, adduct_legend,
                                            mass_model, cfg["decode"]["mass_ppm_tol"])

    seqs, scores, finished, top2_gap = _beam_core(
        model, mem, mem_add_mask, vocab, masks, cfg, device, enforce_sum,
        mass_ctx_list=mass_ctx_list, class_logp=class_logp)
    head_logp = _class_head_logp(model, mem, batch, vocab, cfg, device)
    return _finalize(seqs, scores, finished, top2_gap, batch, vocab, cfg,
                     mass_model, adduct_legend, device,
                     infer_adduct=infer_adduct, adduct_probs=adduct_probs,
                     polarity_legend=polarity_legend, head_logp=head_logp)


def _class_head_logp(model, mem, batch, vocab, cfg, device):
    """(B,V) raw log P(class) from the class head, scattered to class vocab ids (0
    elsewhere), for the finalize rerank term. None when the term is off / no head.

    If ``decode.class_finalize_ion_gated`` is set, samples WITHOUT a class-diagnostic
    ion (CAR 85.03/144.11, PC 184.0733; positive-mode) are zeroed out — so the head
    term only re-ranks spectra that actually carry diagnostic-ion evidence, leaving
    non-diagnostic spectra at the baseline decode (cuts the library/all regression)."""
    if float(cfg["decode"].get("class_finalize_weight", 0.0)) == 0.0 \
            and not cfg["decode"].get("class_path_arbitration"):
        return None
    if getattr(model, "class_head", None) is None or getattr(model, "class_vocab_ids", None) is None:
        return None
    cl = model.class_logits_decode(mem, batch).float()
    lp = torch.log_softmax(cl, dim=-1)
    out = torch.zeros(mem.shape[0], len(vocab), device=device)
    out[:, model.class_vocab_ids.to(device)] = lp
    if cfg["decode"].get("class_finalize_ion_gated"):
        gate = _diag_ion_gate(batch, (85.03, 144.11, 184.0733), device)   # (B,)
        out = out * gate[:, None]
    return out.detach().cpu().numpy()


def _diag_ion_gate(batch, centers, device, tol=0.02, floor=0.02):
    """(B,) 1.0 if a positive-mode peak matches any diagnostic-ion center above a
    per-spectrum max-normalized intensity floor, else 0.0."""
    mz, inten, pad, pol = batch["mz"], batch["intensity"], batch["peak_mask"], batch["polarity"]
    mx = inten.masked_fill(pad, 0.0).amax(1, keepdim=True).clamp_min(1e-9)
    rel = inten / mx
    cen = torch.tensor(centers, device=device)[None, None, :]            # (1,1,C)
    hit = ((mz[:, :, None] - cen).abs() <= tol) & (~pad)[:, :, None] & (rel[:, :, None] >= floor)
    present = hit.any(2).any(1)                                          # (B,)
    return (present & (pol == 1)).to(mz.dtype)


def _class_prior_logp(model, mem, batch, vocab, cfg, device):
    """Build the ``(B, V)`` class-prior fusion tensor for ``_beam_core``, or None.

    Gated on ``decode.class_prior_lambda != 0`` AND a present ``class_head``; returns
    ``lambda * log_softmax(class_head logits)`` scattered onto the head's class vocab
    ids (0 elsewhere). Uses ``model.class_logits_decode`` so v2 ion features (if any)
    feed the head. lambda=0 / no head => None => decode byte-identical.
    """
    lam = float(cfg["decode"].get("class_prior_lambda", 0.0))
    if lam == 0.0 or getattr(model, "class_head", None) is None:
        return None
    cvids = getattr(model, "class_vocab_ids", None)
    if cvids is None:
        return None
    cl = model.class_logits_decode(mem, batch).float()       # (B, n_classes)
    lp = torch.log_softmax(cl, dim=-1)
    out = torch.zeros(mem.shape[0], len(vocab), device=device)
    out[:, cvids.to(device)] = lam * lp
    return out


def _valid_modifiers_table(mass_model):
    """``{class -> [modifier strings]}`` that appear in the mass table's signatures
    (keys ``"class|modifier|n_ether|n_plasm"``). These are the legally-valid
    modifiers used to rescue an otherwise mass-infeasible class in the class-level
    prune (:func:`grammar.feasible_class_ids`). Memoized on the model."""
    cached = getattr(mass_model, "_valid_modifiers_cache", None)
    if cached is not None:
        return cached
    out: dict = {}
    for tbl in (getattr(mass_model, "exact_sig", None),
                getattr(mass_model, "cand_sig", None)):
        if not tbl:
            continue
        for key in tbl:
            parts = key.split("|")
            if len(parts) >= 2 and parts[1]:
                out.setdefault(parts[0], set()).add(parts[1])
    out = {k: sorted(v) for k, v in out.items()}
    try:
        mass_model._valid_modifiers_cache = out
    except Exception:
        pass
    return out


def _build_mass_ctx(batch, adduct_ids, adduct_legend, mass_model, tol):
    """Build the per-sample MassCtx list for A1 (None where not applicable)."""
    prec = batch["precursor_mz"].detach().cpu().numpy()
    aids = (adduct_ids.detach().cpu().numpy()
            if hasattr(adduct_ids, "detach") else np.asarray(adduct_ids))
    vmods = _valid_modifiers_table(mass_model)
    out = []
    for b in range(len(aids)):
        a = adduct_legend[int(aids[b])]
        p = float(prec[b])
        if a not in ADDUCTS or not np.isfinite(p):
            out.append(None); continue
        M = neutral_mass_from_precursor(p, a)
        if M is None or M <= 0:
            out.append(None); continue
        out.append(MassCtx(M=M, prec_mz=p, adduct=a, tol=tol,
                           headgroup_lookup=mass_model.headgroup_candidates,
                           valid_modifiers=vmods))
    return out


def _prior_adduct_ids(batch, adduct_probs, adduct_legend, polarity_legend):
    """Per-sample adduct id = argmax of the adduct-head prior restricted to the
    known polarity (deployable single-pass A1). Used only to imply the neutral
    mass for the SUM constraint; the *reported* adduct is still inferred in
    finalize (prior + per-candidate mass consistency)."""
    pol_ids = batch["polarity"].detach().cpu().numpy()
    legend_index = {a: i for i, a in enumerate(adduct_legend)}
    out = np.zeros(len(pol_ids), dtype=np.int64)
    for b in range(len(pol_ids)):
        polarity = polarity_legend[int(pol_ids[b])]
        cands = candidate_adducts(polarity, adduct_legend)
        best_i, best_p = 0, -1.0
        for a in cands:
            i = legend_index.get(a)
            if i is None:
                continue
            p = float(adduct_probs[b, i])
            if p > best_p:
                best_p, best_i = p, i
        out[b] = best_i
    return out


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
    """Best ppm error over a composition's candidate precursor m/z under one adduct.

    Uses the candidate headgroup set (1 mass for trusted signatures, several for
    ambiguous ones, none -> returns None so decode skips the mass prior) and keeps
    the smallest |ppm| — i.e. the composition is mass-consistent if ANY candidate
    headgroup matches the observed precursor.
    """
    mzs = mass_model.precursor_mz_candidates(
        comp.lipid_class, comp.total_c, comp.total_db or 0, comp.total_ox or 0,
        adduct, modifier=comp.modifier, n_chains=len(comp.chains),
        n_ether=comp.n_ether, n_plasm=comp.n_plasm)
    best = None
    for mz in mzs:
        if mz is None or mz <= 0:
            continue
        p = ppm_error(float(prec_obs), mz)
        if best is None or abs(p) < abs(best):
            best = p
    return best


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


def _calib(x: float, c: dict | None) -> float:
    """Apply a locked per-term calibration (standardize) so the unified-score terms
    enter on a comparable scale. ``c={'mean','std'}`` fit offline on the DEV
    calibration fold; ``None``/empty => identity. Non-finite -> 0 (term absent)."""
    if not np.isfinite(x):
        return 0.0
    if not c:
        return float(x)
    return (float(x) - c.get("mean", 0.0)) / (c.get("std", 1.0) or 1.0)


def _arbitrate_class_path(cands, dcfg):
    """Stage-0 unified per-class path arbitration.

    Picks, per lipid class, the best COMPLETE candidate path, scores each class's
    best path with a calibrated, incrementally-weighted unified score
    ``U = z(ll_norm) + w_prior*z(class_prior) + w_mass*mass_term + w_frag*z(frag)``
    and returns the argmax-U candidate. Per-term calibration + weights are LOCKED
    offline (DEV calibration/select folds). Weights default 0 so, with the
    arbitration flag off, this is never called (byte-identical).
    """
    calib = dcfg.get("class_path_calib") or {}
    wp = float(dcfg.get("class_path_w_prior", 0.0))
    wm = float(dcfg.get("class_path_w_mass", 0.0))
    wf = float(dcfg.get("class_path_w_frag", 0.0))
    # best complete path per class (by raw ll_norm; arbitration scores across classes)
    best_by_cls: dict = {}
    for c in cands:
        comp = c["comp"]
        if not comp.ok or comp.lipid_class is None or comp.total_c is None:
            continue
        cur = best_by_cls.get(comp.lipid_class)
        if cur is None or c["logprob_norm"] > cur["logprob_norm"]:
            best_by_cls[comp.lipid_class] = c
    if not best_by_cls:
        return max(cands, key=lambda c: c["rerank"])

    def U(c):
        u = _calib(c["logprob_norm"], calib.get("ll"))
        if wp:
            u += wp * _calib(c.get("class_prior_lp", float("nan")), calib.get("prior"))
        if wm:
            # bounded mass term: 0 if consistent, else -1 (calibration-free, in [-1,0])
            u += wm * (0.0 if c.get("mass_ok") else -1.0)
        if wf:
            fs = c.get("frag_score")
            if fs is not None:
                u += wf * _calib(float(fs), calib.get("frag"))
        return u

    winner = max(best_by_cls.values(), key=U)
    winner["class_path_U"] = U(winner)
    return winner


def _finalize(seqs, scores, finished, top2_gap, batch, vocab, cfg,
              mass_model, adduct_legend, device,
              infer_adduct=False, adduct_probs=None, polarity_legend=None,
              head_logp=None):
    dcfg = cfg["decode"]
    B, beam = scores.shape
    class_finalize_w = float(dcfg.get("class_finalize_weight", 0.0))
    arbitrate = bool(dcfg.get("class_path_arbitration"))
    # ion gate (B,) for class_path_ion_gated: only arbitrate spectra carrying a
    # diagnostic ion; others fall back to the plain rerank pick.
    path_gate = None
    if arbitrate and dcfg.get("class_path_ion_gated"):
        path_gate = _diag_ion_gate(batch, (85.03, 144.11, 184.0733), device
                                   ).detach().cpu().numpy()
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
        # A4.1: observed peaks for chain-fragment reranking (gated; off => unused)
        peaks_mz_b = peaks_int_b = None
        if dcfg.get("frag_rerank"):
            keep = (~batch["peak_mask"][b]).detach().cpu().numpy()
            peaks_mz_b = batch["mz"][b].detach().cpu().numpy()[keep].astype(np.float64)
            peaks_int_b = batch["intensity"][b].detach().cpu().numpy()[keep].astype(np.float64)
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
            # class-head finalize term: add W * logP_head(candidate class) un-amortized,
            # so the discriminative head (not just the length-diluted ll_norm) drives the
            # final pick. Gated by decode.class_finalize_weight (0 => unchanged).
            if head_logp is not None and comp.lipid_class is not None:
                cid = vocab.stoi.get(comp.lipid_class)
                if cid is not None:
                    rerank = rerank + class_finalize_w * float(head_logp[b, cid])
            # class prior for Stage-0 arbitration (independent of the finalize term)
            class_prior_lp = float("nan")
            if head_logp is not None and comp.lipid_class is not None:
                cid2 = vocab.stoi.get(comp.lipid_class)
                if cid2 is not None:
                    class_prior_lp = float(head_logp[b, cid2])
            # A4.1: reward chains witnessed by fragment ions (gated; applicability
            # gate => chainless/non-acyl candidates get None and are unchanged).
            fs = None
            if peaks_mz_b is not None and adduct is not None:
                fs = frag_score(comp, peaks_mz_b, peaks_int_b, prec_obs[b], adduct,
                                tol_ppm=dcfg.get("frag_tol_ppm", 20.0))
                if fs is not None:
                    rerank = rerank + dcfg.get("frag_rerank_weight", 0.5) * fs
            cands.append({"tokens": toks, "comp": comp, "logprob_norm": ll_norm,
                          "logprob": float(raw_scores[b, k]), "ppm": ppm,
                          "mass_ok": mass_ok, "adduct": adduct, "frag_score": fs,
                          "adduct_prob": adduct_prob, "rerank": rerank,
                          "class_prior_lp": class_prior_lp})
        if arbitrate and (path_gate is None or path_gate[b] > 0):
            cands.sort(key=lambda c: c["rerank"], reverse=True)   # stable secondary order
            best = _arbitrate_class_path(cands, dcfg)
        else:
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
def beam_search_shortlist(model, batch, vocab: Vocab, masks: GrammarMasks, cfg: dict,
                          mass_model: CompositionMassModel | None = None,
                          adduct_legend: list[str] | None = None,
                          device=None, enforce_sum: bool = True,
                          infer_adduct: bool = False,
                          polarity_legend: list[str] | None = None,
                          fixed_adduct_ids=None,
                          cat_of: dict | None = None,
                          confusion: dict | None = None,
                          topk_prior: int = 3):
    """Stage-0 EXPLICIT per-class shortlist decode.

    Builds a LABEL-INDEPENDENT class shortlist per sample
    (mass-feasible ∪ top-k class-prior ∪ a pre-fixed confusion expansion), then
    EXPLICITLY decodes one forced-class path per shortlisted class (so every
    shortlisted class is guaranteed a complete path), and arbitrates across the
    per-class best complete paths with the calibrated unified score
    (:func:`_arbitrate_class_path`). Returns the per-sample best dict, same shape
    as :func:`beam_search`.

    ``cat_of``: ``{class_vocab_id -> category_vocab_id}`` (forces a consistent
    category). ``confusion``: ``{class_vocab_id -> [confuser_vocab_ids]}`` (static,
    gold-independent, e.g. CAR<->FA, PC<->SPB).
    """
    device = device or next(model.parameters()).device
    model.eval()
    mem, mem_add_mask = model.encode(batch)
    B = mem.shape[0]
    cat_of = cat_of or {}
    confusion = confusion or {}

    adduct_probs = None
    if infer_adduct and getattr(model, "adduct_head", None) is not None:
        adduct_probs = torch.softmax(model.adduct_head(mem[:, 0]), dim=-1).cpu().numpy()

    # class-head prior over vocab class ids (for shortlist top-k + arbitration term).
    # Computed directly here (the _class_head_logp gate is for the finalize term).
    head_logp = None
    cvids = getattr(model, "class_vocab_ids", None)
    if getattr(model, "class_head", None) is not None and cvids is not None:
        cl = model.class_logits_decode(mem, batch).float()
        lp = torch.log_softmax(cl, dim=-1)
        out = torch.zeros(mem.shape[0], len(vocab), device=device)
        out[:, cvids.to(device)] = lp
        head_logp = out.detach().cpu().numpy()
    class_ids = sorted(int(i) for i in np.where(masks.m_class)[0])

    # A1 mass context (same derivation as beam_search)
    mass_ctx_list = None
    if cfg["decode"].get("mass_constrain_sum") and mass_model is not None and adduct_legend is not None:
        aids = fixed_adduct_ids
        if aids is None and adduct_probs is not None and polarity_legend is not None:
            aids = _prior_adduct_ids(batch, adduct_probs, adduct_legend, polarity_legend)
        if aids is not None:
            mass_ctx_list = _build_mass_ctx(batch, aids, adduct_legend,
                                            mass_model, cfg["decode"]["mass_ppm_tol"])

    # per-sample label-independent shortlist (sets of class vocab ids)
    prior_topk = None
    if head_logp is not None:
        cid_arr = np.array(class_ids)
        hl = head_logp[:, cid_arr]                       # (B, n_class) log-probs
        order = np.argsort(-hl, axis=1)[:, :max(topk_prior, 0)]
        prior_topk = [set(int(cid_arr[j]) for j in order[b]) for b in range(B)]
    shortlist = []
    for b in range(B):
        s = set()
        if mass_ctx_list is not None and mass_ctx_list[b] is not None:
            kept, _pruned = feasible_class_ids(masks, mass_ctx_list[b])
            s |= set(int(i) for i in kept)
        else:
            s |= set(class_ids)                          # no mass info -> all classes
        if prior_topk is not None:
            s |= prior_topk[b]
        for c in list(s):                                # static confusion expansion
            s |= set(confusion.get(c, ()))
        s = {c for c in s if c in class_ids}             # keep only real class tokens
        shortlist.append(s)

    union = sorted(set().union(*shortlist)) if shortlist else []

    # inner finalize must NOT recurse into arbitration (it returns each forced
    # class's best COMPLETE path; the cross-class arbitration happens below)
    import copy
    inner_cfg = copy.deepcopy(cfg)
    inner_cfg["decode"]["class_path_arbitration"] = False

    per_class = {}                                       # class_id -> list of B dicts
    for c in union:
        fcls = np.full(B, c, dtype=np.int64)
        fcat = np.full(B, cat_of.get(c, -1), dtype=np.int64)
        if (fcat < 0).any():                             # need a category to force
            # fall back: leave category free (grammar allows class regardless)
            fcat = None
        seqs, scores, finished, top2_gap = _beam_core(
            model, mem, mem_add_mask, vocab, masks, cfg, device, enforce_sum,
            mass_ctx_list=mass_ctx_list, class_logp=None,
            force_cat_ids=fcat, force_class_ids=fcls)
        per_class[c] = _finalize(
            seqs, scores, finished, top2_gap, batch, vocab, inner_cfg,
            mass_model, adduct_legend, device, infer_adduct=infer_adduct,
            adduct_probs=adduct_probs, polarity_legend=polarity_legend,
            head_logp=head_logp)

    dcfg = cfg["decode"]
    results = []
    for b in range(B):
        cands = [per_class[c][b] for c in union if c in shortlist[b]]
        if not cands:                                    # safety: unconstrained decode
            return beam_search(model, batch, vocab, masks, cfg, mass_model,
                               adduct_legend, device=device, enforce_sum=enforce_sum,
                               infer_adduct=infer_adduct, polarity_legend=polarity_legend,
                               fixed_adduct_ids=fixed_adduct_ids)
        best = _arbitrate_class_path(cands, dcfg)
        best["candidates"] = cands
        best["shortlist_size"] = len(shortlist[b])
        results.append(best)
    return results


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
                           infer_adduct=False, polarity_legend=polarity_legend,
                           fixed_adduct_ids=true_adduct)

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
            polarity_legend=polarity_legend,
            fixed_adduct_ids=torch.full_like(unk, ai))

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
