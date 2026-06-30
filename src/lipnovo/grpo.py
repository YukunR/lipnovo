"""GRPO / minimum-risk sequence-level fine-tuning for LipNovo.

Trains the decoder UNDER the deployed single-mode A1 grammar+mass constrained
decode (the path ``03_evaluate --mass-constrain-sum`` measures), so the policy
learns to be self-consistent and the A1 cascade / exposure bias are attacked
directly. Reward = graded label-match (MRT, the driver) + a small bounded
mass-consistency tie-breaker; anchored by teacher-forced CE + KL-to-reference.

All policy forwards run in ``model.eval()`` (dropout off) so the sampling and the
log-prob recompute use the SAME distribution (unbiased policy gradient) and match
the eval-mode deployment decode.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data.targets import parse_tokens
from .decode import (NEG, _sample_core, _seq_tokens, _implied_ppm,
                     _prior_adduct_ids, _build_mass_ctx)
from .model.grammar import new_state


def _gold_reachable(gold_ids, vocab, masks, enforce_sum, mass_ctx) -> bool:
    """Can the gold target be produced under the A1+grammar constraint?

    Replays the gold token ids through a fresh ``GrammarState`` (with the same
    ``MassCtx`` the rollouts use) and checks every gold token is in ``allowed()``.
    False => no rollout can ever reach gold (wrong adduct prior / edge-case sig /
    ppm tol) => the sample is excluded from the policy-gradient (CE-anchored only).
    """
    st = new_state(masks, enforce_sum, mass_ctx)
    for tid in gold_ids:
        tid = int(tid)
        if tid == vocab.pad_id:
            break
        if not st.allowed()[tid]:
            return False
        st.step(tid)
        if tid == vocab.eos_id:
            break
    return True


def _graded_match(pred, gold) -> float:
    """Nested label-match reward: molecular 1.0 > species 0.6 > class 0.3 > 0."""
    if pred is None or not pred.ok or pred.lipid_class is None:
        return 0.0
    if pred.molecular_key() == gold.molecular_key():
        return 1.0
    if pred.species_key() == gold.species_key():
        return 0.6
    if pred.lipid_class == gold.lipid_class:
        return 0.3
    return 0.0


def _expand(mem, mem_add_mask, G):
    """(B,M,d),(B,1,1,M) -> (B*G,M,d),(B*G,1,1,M)."""
    B, M, d = mem.shape
    me = mem.unsqueeze(1).expand(B, G, M, d).reshape(B * G, M, d)
    ma = mem_add_mask.unsqueeze(1).expand(B, G, 1, 1, M).reshape(B * G, 1, 1, M)
    return me, ma


def _masked_token_logp(decoder, dec_in, mem_e, mam_e, tgt, step_mask):
    """Per-token log-prob of ``tgt`` under the masked-policy distribution.

    Applies the saved ``step_mask`` support before log_softmax so the log-prob
    matches the distribution the rollout sampled from. Returns (N, max_len)."""
    logits = decoder(dec_in, mem_e, mam_e)                  # (N, max_len, V)
    logp = F.log_softmax(logits.masked_fill(~step_mask, NEG), dim=-1)
    return logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)   # (N, max_len)


def grpo_step(model, ref_model, batch, vocab, masks, cfg, mass_model,
              adduct_legend, polarity_legend, loss_fn, device, gcfg, step):
    """One GRPO update over a flat single-mode batch. Returns (loss, metrics).

    Caller does backward + optimizer step. ``model`` is put in eval() (dropout off)
    for distribution consistency; grad still flows.
    """
    dcfg = cfg["decode"]
    G = int(gcfg.get("group", 6))
    temp = float(gcfg.get("temperature", 1.0))
    w_mass = float(gcfg.get("w_mass", 0.1))
    tau_ppm = float(gcfg.get("tau_ppm", 20.0))
    valid_pen = float(gcfg.get("valid_pen", 0.5))
    var_eps = float(gcfg.get("var_eps", 1e-3))
    beta = float(gcfg.get("beta", 0.01))
    beta_adduct = float(gcfg.get("beta_adduct", 0.0))
    alpha = float(gcfg.get("alpha", 1.0))
    pg_w = float(gcfg.get("pg_weight", 1.0))

    model.eval()                                            # dropout OFF (consistency)
    batch = dict(batch)
    batch["adduct_in"] = torch.zeros_like(batch["adduct"])  # <unk> (deployment)

    # --- encode once WITH grad ---
    mem, mem_add_mask = model.encode(batch)
    B = mem.shape[0]; V = len(vocab)

    # --- A1 mass_ctx (deployable: adduct-head prior, restricted to polarity) ---
    mass_ctx_list, aids = None, None
    if dcfg.get("mass_constrain_sum") and mass_model is not None and adduct_legend is not None:
        if gcfg.get("mass_ctx_adduct", "prior") == "true":
            aids = batch["adduct"].detach().cpu().numpy()
        elif getattr(model, "adduct_head", None) is not None and polarity_legend is not None:
            with torch.no_grad():
                ap = torch.softmax(model.adduct_head(mem[:, 0]), dim=-1).detach().cpu().numpy()
            aids = _prior_adduct_ids(batch, ap, adduct_legend, polarity_legend)
        if aids is not None:
            mass_ctx_list = _build_mass_ctx(batch, aids, adduct_legend,
                                            mass_model, dcfg["mass_ppm_tol"])

    # --- rollout (no grad, detached mem) ---
    seqs, step_mask, finished = _sample_core(
        model, mem.detach(), mem_add_mask.detach(), vocab, masks, cfg, device,
        enforce_sum=True, mass_ctx_list=mass_ctx_list, group=G, temperature=temp)
    max_len = seqs.shape[2] - 1

    # --- gold comps + reachability ---
    target = batch["target"]
    prec_obs = batch["precursor_mz"].detach().cpu().numpy()
    gold_comps, reachable = [], np.zeros(B, dtype=bool)
    for b in range(B):
        gold_ids = target[b].tolist()
        gtoks = [vocab.tokens[i] for i in gold_ids if i != vocab.pad_id]
        gold_comps.append(parse_tokens(gtoks))
        mc = mass_ctx_list[b] if mass_ctx_list is not None else None
        reachable[b] = _gold_reachable(gold_ids, vocab, masks, True, mc)

    # --- rewards ---
    rewards = np.zeros((B, G), dtype=np.float32)
    mol_hit = np.zeros((B, G), dtype=np.float32)
    fin = finished.detach().cpu().numpy()
    for b in range(B):
        a_str = adduct_legend[int(aids[b])] if aids is not None else None
        gold = gold_comps[b]
        for g in range(G):
            comp = parse_tokens(_seq_tokens(seqs[b, g].tolist(), vocab))
            r = _graded_match(comp, gold)
            mol_hit[b, g] = 1.0 if r >= 1.0 else 0.0
            if not (comp.ok and bool(fin[b, g])):
                r -= valid_pen
            else:
                if (w_mass > 0 and a_str is not None and mass_model is not None
                        and comp.lipid_class and comp.total_c is not None
                        and np.isfinite(prec_obs[b])):
                    p = _implied_ppm(mass_model, comp, a_str, prec_obs[b])
                    if p is not None:
                        r += w_mass * float(np.exp(-abs(p) / tau_ppm))
            rewards[b, g] = r

    # --- advantages (skip unreachable-gold + zero-variance groups) ---
    adv = np.zeros((B, G), dtype=np.float32)
    use_b = np.zeros(B, dtype=bool)
    for b in range(B):
        if not reachable[b]:
            continue
        r = rewards[b]
        std = float(r.std())
        if std < var_eps:
            continue
        adv[b] = (r - r.mean()) / (std + 1e-6)
        use_b[b] = True
    adv_t = torch.from_numpy(adv).to(device)
    use_t = torch.from_numpy(use_b.astype(np.float32)).to(device)

    # --- grad log-prob of sampled seqs under the masked policy ---
    N = B * G
    dec_in = seqs[:, :, :max_len].reshape(N, max_len)        # BOS..tok_{L-1}
    tgt = seqs[:, :, 1:max_len + 1].reshape(N, max_len)       # tok_1..tok_L
    sm = step_mask.reshape(N, max_len, V)
    mem_e, mam_e = _expand(mem, mem_add_mask, G)
    tok_logp = _masked_token_logp(model.decoder, dec_in, mem_e, mam_e, tgt, sm)
    valid = (tgt != vocab.pad_id).float()                    # generated positions
    seq_logp = (tok_logp * valid).sum(-1) / valid.sum(-1).clamp_min(1.0)
    seq_logp = seq_logp.view(B, G)
    pg = -(adv_t * seq_logp) * use_t[:, None]
    pg_loss = pg.sum() / (use_t.sum().clamp_min(1.0) * G)

    # --- KL to frozen reference (k3 estimator) ---
    with torch.no_grad():
        ref_mem, ref_mam = ref_model.encode(batch)
        ref_me, ref_ma = _expand(ref_mem, ref_mam, G)
        ref_tok_logp = _masked_token_logp(ref_model.decoder, dec_in, ref_me, ref_ma, tgt, sm)
    diff = (ref_tok_logp - tok_logp)
    kl_tok = torch.exp(diff) - diff - 1.0
    kl = (kl_tok * valid).sum() / valid.sum().clamp_min(1.0)

    # --- adduct-prior KL to reference (protects the A1 mass_ctx input) ---
    # The mass reward can be satisfied by a wrong-adduct/wrong-species pair, drifting
    # the adduct prior that builds mass_ctx. Anchor softmax(adduct_head(mem[:,0])) to
    # the frozen reference's prior (reuses the no-grad ref_mem above).
    adduct_kl = mem.new_zeros(())
    if beta_adduct > 0 and getattr(model, "adduct_head", None) is not None:
        logp_a = F.log_softmax(model.adduct_head(mem[:, 0]), dim=-1)
        with torch.no_grad():
            p_ref = F.softmax(ref_model.adduct_head(ref_mem[:, 0]), dim=-1)
        adduct_kl = F.kl_div(logp_a, p_ref, reduction="batchmean")

    # --- CE anchor (supervised; reuse the grad mem) ---
    out = {"logits": model.decoder(batch["dec_in"], mem, mem_add_mask),
           "mass_pred": None,
           "adduct_logits": (model.adduct_head(mem[:, 0])
                             if getattr(model, "adduct_head", None) is not None else None)}
    sup = loss_fn(out, batch, step)

    total = pg_w * pg_loss + beta * kl + beta_adduct * adduct_kl + alpha * sup["loss"]

    metrics = {
        "loss": float(total.detach()),
        "pg": float(pg_loss.detach()),
        "kl": float(kl.detach()),
        "adduct_kl": float(adduct_kl.detach()),
        "ce": float(sup["ce"]),
        "sup": float(sup["loss"].detach()),
        "reward": float(rewards.mean()),
        "reward_best": float(rewards.max(axis=1).mean()),
        "mol_hit": float(mol_hit.mean()),
        "reachable": float(reachable.mean()),
        "groups_used": float(use_b.mean()),
        "adduct_acc": float(sup["adduct_acc"]),
    }
    return total, metrics
