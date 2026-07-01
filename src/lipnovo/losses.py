"""Training losses: cross-entropy, mass-consistency, and sum-consistency."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data.targets import ROLE_TC, ROLE_TDB, ROLE_TOX, ROLE_CC, ROLE_CDB, ROLE_COX


class LipNovoLoss(nn.Module):
    """Combines token CE, neutral-mass regression, and sum-consistency.

    Parameters
    ----------
    pad_id : int
        Padding token id (ignored in CE and in the sum penalty).
    int_value : torch.Tensor
        ``(V,)`` integer value of each token id (0 for non-integer tokens), used
        to compute the model's expected integer at each slot.
    cfg_loss : dict
        Loss weights (``w_ce``, ``w_mass``, ``w_sum``, ``sum_ramp_steps``).
    """

    def __init__(self, pad_id: int, int_value: torch.Tensor, cfg_loss: dict,
                 label_smoothing: float = 0.1,
                 class_token_mask: torch.Tensor | None = None,
                 class_freq_weight: torch.Tensor | None = None,
                 car_idx: int | None = None, fa_idx: int | None = None,
                 class_margin_pairs: list | None = None) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.register_buffer("int_value", int_value.float(), persistent=False)
        # (V,) float mask: 1.0 at category/class ("identity") token ids, else 0.0.
        # Used to upweight the lipid-class CE (see class_ce_weight). None => no
        # identity reweighting (plain token-mean).
        if class_token_mask is None:
            class_token_mask = torch.zeros_like(int_value)
        self.register_buffer("class_token_mask", class_token_mask.float(), persistent=False)
        self.w_ce = cfg_loss["w_ce"]
        self.w_mass = cfg_loss["w_mass"]
        self.w_sum = cfg_loss["w_sum"]
        self.w_adduct = cfg_loss.get("w_adduct", 0.0)
        # Lever A: multiply the CE of category/class tokens by this factor so a
        # class miss (which A1 multiplies into a wrong carbon count) outweighs the
        # 9th-integer token. 1.0 == plain token-mean (warm-start-identical).
        self.class_ce_weight = float(cfg_loss.get("class_ce_weight", 1.0))

        # upweight experimental samples (vs idealized in-silico) in the CE; 1.0 =
        # plain token-mean (original behaviour).
        self.exp_weight = float(cfg_loss.get("experimental_weight", 1.0))
        self.sum_ramp = max(int(cfg_loss.get("sum_ramp_steps", 0)), 1)
        # mass-head loss: "ppm" = scale-invariant relative error (default), "da" =
        # legacy scaled-Da smooth-L1. ppm keeps a meaningful gradient/weight across
        # the whole m/z range instead of collapsing to ~0 once the prediction is
        # roughly right (the Da term goes quadratic-near-zero and vanishes).
        self.mass_loss = str(cfg_loss.get("mass_loss", "ppm"))
        self.mass_beta = float(cfg_loss.get("mass_beta_ppm", 3000.0))  # huber knee, ppm
        self.mass_clamp = float(cfg_loss.get("mass_ppm_clamp", 1.0e6))  # tail/nan guard
        # ramp w_mass from 0 so the (relatively large, early) ppm error can't
        # dominate the gradient budget before the head locks onto precursor m/z.
        self.mass_ramp = max(int(cfg_loss.get("mass_ramp_steps", 1)), 1)
        self.label_smoothing = label_smoothing

        # Discriminative class-prior head loss (CAR->FA / PC->SPB fix). v1 = plain
        # CE on the class head over batch["class_id"]; the GPU-2 ablation flips
        # class_balanced=true to use the inverse-frequency class weight. No focal,
        # no experimental upweight (kept single-factor). w==0 => head untrained.
        self.w_class_head = float(cfg_loss.get("class_total_weight",
                                               cfg_loss.get("class_head_weight", 0.0)))
        self.class_head_ramp = max(int(cfg_loss.get("class_head_ramp_steps", 1)), 1)
        self.class_balanced = bool(cfg_loss.get("class_balanced", False))
        if class_freq_weight is not None:
            self.register_buffer("class_freq_weight",
                                 class_freq_weight.float(), persistent=False)
        else:
            self.class_freq_weight = None
        # 2a: upweight EXPERIMENTAL rows in the class-head CE (domain-gap fix). Reuses
        # self.exp_weight + the is_exp mask. 1.0 => plain mean (control).
        self.class_exp_weight = float(cfg_loss.get("class_head_exp_weight",
                                                   cfg_loss.get("experimental_weight", 1.0)))
        # v5 Stage-2: generalized hard-negative margin over a list of class pairs
        # (CAR-FA, PC-SPB, ...) on the COMBINED class logits. Each pair = (a_idx,
        # b_idx, margin). Per-row gated: round-1 rule applies the margin only when
        # the model SEES the gold adduct (adduct_in == adduct), else off; an optional
        # batch["margin_feasible"] (B, n_pairs) further restricts to rows where the
        # confuser is mass-feasible. Off (weight 0) => control. car_idx/fa_idx kept
        # for back-compat (synthesizes a single CAR-FA pair if no list is given).
        self.class_margin_w = float(cfg_loss.get("class_margin_weight",
                                                 cfg_loss.get("car_fa_margin_weight", 0.0)))
        default_margin = float(cfg_loss.get("car_fa_margin", 2.0))
        pairs = class_margin_pairs
        if pairs is None and car_idx is not None and fa_idx is not None:
            pairs = [(car_idx, fa_idx, default_margin)]
        self.class_margin_pairs = pairs or []
        self.car_idx = car_idx
        self.fa_idx = fa_idx

    def _sum_penalty(self, logits, roles):
        """Squared imbalance between expected chain sums and expected totals."""
        probs = F.softmax(logits, dim=-1)
        exp_val = probs @ self.int_value                 # (B, L) expected integer
        out = logits.new_zeros(())

        def total(role):  # (B,) sum of expected values at this role's positions
            return (exp_val * (roles == role)).sum(dim=1)

        for tot_role, chain_role in ((ROLE_TC, ROLE_CC),
                                     (ROLE_TDB, ROLE_CDB),
                                     (ROLE_TOX, ROLE_COX)):
            has_chain = (roles == chain_role).any(dim=1)  # molecular-species only
            diff = total(chain_role) - total(tot_role)
            out = out + (diff[has_chain] ** 2).sum()
        denom = roles.shape[0]
        return out / max(denom, 1)

    def forward(self, out: dict, batch: dict, step: int) -> dict:
        logits = out["logits"]
        target = batch["target"]
        B, L, V = logits.shape
        tok_ce = F.cross_entropy(
            logits.reshape(-1, V), target.reshape(-1),
            ignore_index=self.pad_id, label_smoothing=self.label_smoothing,
            reduction="none").view(B, L)
        mask = (target != self.pad_id).float()
        wmask = mask
        # weight each sample's tokens; experimental (not unknown, not in-silico)
        # are upweighted so the ~4% real spectra shape the model. exp_weight==1.0
        # recovers the plain token-mean CE.
        if self.exp_weight != 1.0 and "label_source" in batch:
            ls = batch["label_source"]
            is_exp = (ls != 0) & (ls != 2)                  # see preprocess legend
            w = torch.where(is_exp, torch.full_like(mask[:, 0], self.exp_weight),
                            torch.ones_like(mask[:, 0]))
            wmask = wmask * w[:, None]
        # Lever A: upweight category/class ("identity") token positions so the
        # class CE outweighs an integer token. class_ce_weight==1.0 => unchanged.
        if self.class_ce_weight != 1.0:
            posw = 1.0 + (self.class_ce_weight - 1.0) * self.class_token_mask[target]
            wmask = wmask * posw
        ce = (tok_ce * wmask).sum() / wmask.sum().clamp_min(1.0)

        mass = logits.new_zeros(())
        if out.get("mass_pred") is not None:
            nm = batch["neutral_mass"]
            valid = torch.isfinite(nm) & (nm > 0)
            if valid.any():
                pred = out["mass_pred"][valid]
                tgt = nm[valid]
                if self.mass_loss == "da":
                    # legacy: scale to ~unit range (masses ~ hundreds of Da)
                    mass = F.smooth_l1_loss(pred / 1000.0, tgt / 1000.0)
                else:
                    # scale-invariant relative error in ppm; huber knee at
                    # mass_beta ppm, clamped only to guard tails/NaNs.
                    rel_ppm = ((pred - tgt) / tgt * 1.0e6).clamp(
                        -self.mass_clamp, self.mass_clamp)
                    mass = F.smooth_l1_loss(rel_ppm, torch.zeros_like(rel_ppm),
                                            beta=self.mass_beta)

        sum_pen = self._sum_penalty(logits, batch["roles"])
        w_sum = self.w_sum * min(step / self.sum_ramp, 1.0)
        w_mass = self.w_mass * min(step / self.mass_ramp, 1.0)

        # adduct prediction (ignore samples whose true adduct is <unk> = id 0)
        adduct = logits.new_zeros(())
        adduct_acc = logits.new_zeros(())
        if out.get("adduct_logits") is not None and self.w_adduct > 0:
            al = out["adduct_logits"]
            if al.dim() == 3:                       # (B,S,A) slotted -> per present slot
                tgt = batch["adduct"]               # (B,S)
                pres = batch["slot_present"]
                al = al[pres]; tgt = tgt[pres]      # (N,A), (N,)
            else:
                tgt = batch["adduct"]               # (B,)
            adduct = F.cross_entropy(al, tgt, ignore_index=0)
            with torch.no_grad():
                sup = tgt != 0
                if sup.any():
                    pred = al.argmax(-1)
                    adduct_acc = (pred[sup] == tgt[sup]).float().mean()

        total = (self.w_ce * ce + w_mass * mass + w_sum * sum_pen
                 + self.w_adduct * adduct)

        # Discriminative class-prior head: CE on the full-spectrum class classifier.
        class_loss = logits.new_zeros(())
        class_acc = logits.new_zeros(())
        margin_loss = logits.new_zeros(())
        cl = out.get("class_logits")
        if cl is not None and self.w_class_head > 0:
            ctgt = batch["class_id"]                          # (B,) legend idx
            weight = self.class_freq_weight if self.class_balanced else None
            ce_c = F.cross_entropy(cl, ctgt, weight=weight, reduction="none")  # (B,)
            # 2a: experimental upweight on the class CE (is_exp = not unknown/in_silico)
            if self.class_exp_weight != 1.0 and "label_source" in batch:
                ls = batch["label_source"]
                is_exp = (ls != 0) & (ls != 2)
                wc = torch.where(is_exp, torch.full_like(ce_c, self.class_exp_weight),
                                 torch.ones_like(ce_c))
                class_loss = (ce_c * wc).sum() / wc.sum().clamp_min(1.0)
            else:
                class_loss = ce_c.mean()
            with torch.no_grad():
                class_acc = (cl.argmax(-1) == ctgt).float().mean()
            # v5: generalized hard-negative margin over the configured class pairs,
            # on the COMBINED logits, per-row gated by adduct visibility (+ optional
            # mass feasibility). For pair (a,b,m): gold-a rows want logit[a]-logit[b]>=m;
            # gold-b rows want logit[b]-logit[a]>=m.
            if self.class_margin_w > 0 and self.class_margin_pairs:
                seen = None
                if "adduct_in" in batch and "adduct" in batch:
                    sv = (batch["adduct_in"] == batch["adduct"]).to(cl.dtype)
                    seen = sv.amax(dim=1) if sv.dim() > 1 else sv      # (B,): any slot sees gold adduct
                feas = batch.get("margin_feasible")        # (B, n_pairs) or None
                for pi, (a, b, m) in enumerate(self.class_margin_pairs):
                    diff = cl[:, a] - cl[:, b]
                    is_a = (ctgt == a).to(cl.dtype)
                    is_b = (ctgt == b).to(cl.dtype)
                    gate = torch.ones_like(diff)
                    if seen is not None:
                        gate = gate * seen
                    if feas is not None:
                        gate = gate * feas[:, pi].to(cl.dtype)
                    hinge = (torch.clamp(m - diff, min=0.0) * is_a
                             + torch.clamp(m + diff, min=0.0) * is_b) * gate
                    denom = ((is_a + is_b) * gate).sum().clamp_min(1.0)
                    margin_loss = margin_loss + hinge.sum() / denom
            w_class = self.w_class_head * min(step / self.class_head_ramp, 1.0)
            total = total + w_class * class_loss + self.class_margin_w * margin_loss

        return {"loss": total, "ce": ce.detach(), "mass": mass.detach(),
                "sum": sum_pen.detach(), "adduct": adduct.detach(),
                "adduct_acc": adduct_acc.detach(), "w_sum": torch.tensor(w_sum),
                "class_head": class_loss.detach(),
                "class_head_acc": class_acc.detach(),
                "car_fa_margin": margin_loss.detach()}
