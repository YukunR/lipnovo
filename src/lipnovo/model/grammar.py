"""Token-grammar finite-state machine for constrained decoding.

Encodes the verified target grammar and enforces sum-consistency at decode time:

    category, class, (opt modifier), <SUM>, C, DB, Ox,
        ( <CHAIN>, (opt prefix), C, DB, Ox )*, <EOS>

* **Grammar masking** — only role-appropriate tokens may be emitted at each step,
  so the model can never produce a malformed sequence.
* **Sum-consistency** — chain C/DB/Ox are masked to not exceed the remaining
  budget (declared totals minus chains so far); ``<EOS>`` is permitted only when
  no chains have been emitted (species-level) or the budgets are exhausted. This
  is the hard, decode-time counterpart of the training penalty in ``losses.py``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..data.vocab import Vocab
from ..chem.lipid_mass import CH2, H2, OXY, precursor_mz_from_neutral, ppm_error


def load_class_chaincount(cfg: dict) -> dict | None:
    """Load the class->max-chains table if configured and present, else None."""
    p = (cfg.get("data") or {}).get("class_chaincount_path")
    if not p:
        return None
    path = Path(p)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_class_diagnostic_ions(cfg: dict) -> dict | None:
    """Load the D3 class-diagnostic-ion table if configured and present, else None.

    Built by scripts/12_build_diag_ions.py -> data_processed/class_diagnostic_ions.json
    = {"classes": {class -> polarity -> [{kind, value, ...}]}, "params": {...}}.
    Returns the inner dict (classes + params) or None.
    """
    p = (cfg.get("data") or {}).get("class_diagnostic_ions_path")
    if not p:
        return None
    path = Path(p)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))

# expectation stages
E_CAT, E_CLASS, E_MOD_OR_SUM, E_TC, E_TDB, E_TOX, \
    E_CHAIN_OR_EOS, E_PREFIX_OR_C, E_CC, E_CDB, E_COX, E_DONE = range(12)


class GrammarMasks:
    """Precomputed role masks for a vocabulary (numpy bool over vocab size)."""

    BIG = 1_000_000   # "no constraint" chain cap

    def __init__(self, vocab: Vocab, class_max_chains: dict | None = None) -> None:
        self.vocab = vocab
        V = len(vocab)
        self.V = V
        self.int_value = np.asarray(vocab.int_value, dtype=np.int64)

        def mask_of(ids):
            m = np.zeros(V, dtype=bool)
            for i in ids:
                m[i] = True
            return m

        self.m_cat = mask_of(vocab.id_set(vocab.role_category))
        self.m_class = mask_of(vocab.id_set(vocab.role_class))
        self.m_mod = mask_of(vocab.id_set(vocab.role_modifier))
        self.m_prefix = mask_of(vocab.id_set(vocab.role_chain_prefix))
        self.m_int = mask_of(vocab.id_set(vocab.role_int))
        self.m_sum = mask_of([vocab.sum_id])
        self.m_chain = mask_of([vocab.chain_id])
        self.m_eos = mask_of([vocab.eos_id])

        # Per-class hard cap on chain count (chemistry-true: the lipid class fixes
        # how many acyl/alkyl chains can exist, e.g. LPC=1, PC=2, TG=3, CL=4).
        # Indexed by class token id; BIG (no cap) for unseen/unknown classes so
        # the constraint can only *cap* chains, never force a malformed sequence.
        self.class_cap = np.full(V, self.BIG, dtype=np.int64)
        if class_max_chains:
            for cls, cap in class_max_chains.items():
                if cls in vocab.stoi:
                    self.class_cap[vocab.stoi[cls]] = int(cap)
        self.has_class_cap = bool(class_max_chains)

    def int_le(self, r: int) -> np.ndarray:
        """Mask of integer tokens with value <= r."""
        return self.m_int & (self.int_value <= max(r, 0))

    def int_ids_of_values(self, values) -> np.ndarray:
        """Vocab-bool mask of integer tokens whose value is in ``values`` (a set)."""
        m = np.zeros(self.V, dtype=bool)
        if not values:
            return m
        arr = np.fromiter(values, dtype=np.int64)
        return self.m_int & np.isin(self.int_value, arr)

    @property
    def int_max(self) -> int:
        """Largest integer value present in the vocabulary."""
        if not hasattr(self, "_int_max"):
            vals = self.int_value[self.m_int]
            self._int_max = int(vals.max()) if vals.size else 0
        return self._int_max


@dataclass
class MassCtx:
    """Per-sample mass constraint for A1 (precursor-mass-constrained <SUM> decode).

    Built once per sample (shared by reference across all beams + clones) when an
    adduct hypothesis is fixed for the decode pass. ``headgroup_lookup`` maps a
    resolved signature ``(class, modifier, n_ether, n_plasm)`` to candidate
    headgroup masses (from :meth:`CompositionMassModel.headgroup_candidates`).
    """

    M: float                       # target neutral mass implied by precursor+adduct
    prec_mz: float                 # observed precursor m/z
    adduct: str
    tol: float                     # ppm tolerance (decode.mass_ppm_tol)
    headgroup_lookup: object       # callable(cls, mod, ne, npl) -> list[float]
    db_max: int = 12               # search caps for double-bonds / oxygens
    ox_max: int = 15
    valid_modifiers: object = None # {class -> [modifier str]} from the mass table;
                                   # legally-valid modifiers for the class-prune rescue


def _feasible_set(masks: "GrammarMasks", mc: MassCtx, lipid_class, modifier,
                  n_chains_cap: int):
    """Shared A1 mass-feasibility core. Returns ``(trusted, feasible)``:

    * ``trusted=False`` => no candidate headgroups (untrusted/unknown signature).
    * ``feasible`` => set of ``(C,DB,Ox)`` integer triples whose implied precursor
      m/z is within tolerance (over the candidate headgroups and (n_ether,n_plasm)).

    The single mass implementation reused by both :func:`_build_feasible` (SUM-stage
    projection) and :func:`class_mass_state` (class-level prune) — no duplication.
    """
    nmax = n_chains_cap if n_chains_cap < GrammarMasks.BIG else 4
    bases: list[float] = []
    seen = set()
    for ne in range(0, nmax + 1):
        for npl in range(0, nmax + 1 - ne):
            for h in mc.headgroup_lookup(lipid_class, modifier, ne, npl):
                key = round(h, 4)
                if key not in seen:
                    seen.add(key); bases.append(h)
    if not bases:
        return False, set()

    int_max = masks.int_max
    db_cap = min(mc.db_max, int_max)
    ox_cap = min(mc.ox_max, int_max)
    feasible: set[tuple[int, int, int]] = set()
    for h in bases:
        r0 = mc.M - h
        for db in range(0, db_cap + 1):
            for ox in range(0, ox_cap + 1):
                need = r0 + db * H2 - ox * OXY        # = C * CH2
                if need < -1e-6:
                    continue
                c = int(round(need / CH2))
                if c < 0 or c > int_max:
                    continue
                mz = precursor_mz_from_neutral(h + c * CH2 - db * H2 + ox * OXY, mc.adduct)
                if mz is not None and mz > 0 and abs(ppm_error(mc.prec_mz, mz)) <= mc.tol:
                    feasible.add((c, db, ox))
    return True, feasible


def _build_feasible(masks: "GrammarMasks", mc: MassCtx, lipid_class, modifier,
                    n_chains_cap: int):
    """Enumerate (C,DB,Ox) integer triples whose implied precursor m/z is within
    tolerance, over the candidate headgroups and (n_ether,n_plasm) hypotheses.

    Returns ``None`` when there are no candidate headgroups (signature untrusted/
    unknown -> no constraint) OR when no triple fits the mass. Otherwise returns the
    projection dict consumed by :meth:`GrammarState.allowed` at the SUM stages.
    (External contract unchanged; the body now reuses :func:`_feasible_set`.)
    """
    trusted, feasible = _feasible_set(masks, mc, lipid_class, modifier, n_chains_cap)
    if not trusted or not feasible:
        return None

    c_set = {c for c, _, _ in feasible}
    db_by_c: dict[int, set] = {}
    ox_by_cdb: dict[tuple, set] = {}
    for c, db, ox in feasible:
        db_by_c.setdefault(c, set()).add(db)
        ox_by_cdb.setdefault((c, db), set()).add(ox)
    return {
        "c_mask": masks.int_ids_of_values(c_set),
        "db_mask": {c: masks.int_ids_of_values(s) for c, s in db_by_c.items()},
        "ox_mask": {cd: masks.int_ids_of_values(s) for cd, s in ox_by_cdb.items()},
    }


# --- Class-level mass feasibility (decode.mass_constrain_class) ---------------
CLASS_UNKNOWN, CLASS_INFEASIBLE, CLASS_FEASIBLE = "UNKNOWN", "INFEASIBLE", "FEASIBLE"


def class_mass_state(masks: "GrammarMasks", mc: MassCtx, lipid_class, modifier,
                     n_chains_cap: int) -> str:
    """Explicit 3-state class feasibility under the precursor+adduct mass:

    * ``UNKNOWN``    — signature unsupported (no candidate headgroups) => keep.
    * ``INFEASIBLE`` — trusted signature but NO (C,DB,Ox) fits the mass => prunable.
    * ``FEASIBLE``   — at least one (C,DB,Ox) fits => keep.

    Pure reuse of :func:`_feasible_set` (the same mass implementation as the SUM stage).
    """
    trusted, feasible = _feasible_set(masks, mc, lipid_class, modifier, n_chains_cap)
    if not trusted:
        return CLASS_UNKNOWN
    return CLASS_FEASIBLE if feasible else CLASS_INFEASIBLE


def feasible_class_ids(masks: "GrammarMasks", mc: MassCtx):
    """Split the allowed class-token ids into ``(kept, pruned)`` for the class prune.

    A class is pruned IFF it is ``INFEASIBLE`` at its base signature (modifier=None)
    AND no LEGALLY-VALID modifier rescues it to ``FEASIBLE``. ``UNKNOWN``/``FEASIBLE``
    classes are always kept (untrusted/unsupported stay allowed). The rescue set is
    only ``mc.valid_modifiers[class]`` (modifiers present in the mass table for that
    class) — arbitrary modifiers are never used to rescue.
    """
    valid_mods = getattr(mc, "valid_modifiers", None) or {}
    kept, pruned = [], []
    for cid in np.where(masks.m_class)[0]:
        cid = int(cid)
        cls = masks.vocab.tokens[cid]
        cap = int(masks.class_cap[cid])
        if class_mass_state(masks, mc, cls, None, cap) != CLASS_INFEASIBLE:
            kept.append(cid); continue                     # UNKNOWN / FEASIBLE -> keep
        rescued = any(class_mass_state(masks, mc, cls, mod, cap) == CLASS_FEASIBLE
                      for mod in valid_mods.get(cls, ()))
        (kept if rescued else pruned).append(cid)
    return kept, pruned


@dataclass
class GrammarState:
    """Mutable per-beam parse state."""

    masks: GrammarMasks
    stage: int = E_CAT
    tc: int = 0
    tdb: int = 0
    tox: int = 0
    rc: int = 0          # remaining carbons
    rdb: int = 0
    rox: int = 0
    n_chains: int = 0
    cap: int = GrammarMasks.BIG   # per-class max chains (set when class is read)
    finished: bool = False
    enforce_sum: bool = True
    # A1 mass constraint (None => unconstrained, byte-identical to the legacy path)
    mass_ctx: "MassCtx | None" = None
    lipid_class: str | None = None
    modifier: str | None = None
    _feasible: object = None       # cached projection dict / {} sentinel / None=not built
    # Stage-0 explicit per-class decode: force the category/class tokens so a
    # complete path is guaranteed for each shortlisted class (None => free choice).
    force_cat_id: int | None = None
    force_class_id: int | None = None

    def clone(self) -> "GrammarState":
        st = GrammarState(self.masks, self.stage, self.tc, self.tdb, self.tox,
                          self.rc, self.rdb, self.rox, self.n_chains, self.cap,
                          self.finished, self.enforce_sum)
        # share immutable mass context + feasible cache across clones (no recompute)
        st.mass_ctx = self.mass_ctx
        st.lipid_class = self.lipid_class
        st.modifier = self.modifier
        st._feasible = self._feasible
        st.force_cat_id = self.force_cat_id
        st.force_class_id = self.force_class_id
        return st

    def _ensure_feasible(self):
        """Build (once) and return the feasible-(C,DB,Ox) projection, or None when
        the signature has no candidate headgroups (=> no constraint)."""
        if self._feasible is not None:
            return self._feasible or None      # {} sentinel -> None
        feas = _build_feasible(self.masks, self.mass_ctx, self.lipid_class,
                               self.modifier, self.cap)
        self._feasible = feas if feas is not None else {}
        return feas

    def allowed(self) -> np.ndarray:
        m = self.masks
        s = self.stage
        if s == E_CAT:
            if self.force_cat_id is not None:
                mm = np.zeros(m.V, dtype=bool); mm[self.force_cat_id] = True
                return mm
            return m.m_cat
        if s == E_CLASS:
            if self.force_class_id is not None:
                mm = np.zeros(m.V, dtype=bool); mm[self.force_class_id] = True
                return mm
            return m.m_class
        if s == E_MOD_OR_SUM:
            return m.m_mod | m.m_sum | m.m_eos   # <EOS> here = class-level label
        if s in (E_TC, E_TDB, E_TOX):
            if self.mass_ctx is None:
                return m.m_int                  # legacy path: totals unconstrained
            feas = self._ensure_feasible()
            if feas is None:                    # no candidate headgroups -> no constraint
                return m.m_int
            if s == E_TC:
                cm = feas["c_mask"]
            elif s == E_TDB:
                cm = feas["db_mask"].get(self.tc)
            else:
                cm = feas["ox_mask"].get((self.tc, self.tdb))
            allow = (m.m_int & cm) if cm is not None else np.zeros(m.V, dtype=bool)
            if not allow.any():                 # deadlock guard -> fall back unconstrained
                return m.m_int
            return allow
        if s == E_CHAIN_OR_EOS:
            allow = np.zeros(m.V, dtype=bool)
            if self.n_chains == 0:
                allow |= m.m_chain | m.m_eos    # species-level may end here
            else:
                room = self.n_chains < self.cap   # class-specific chain-count cap
                if room and (not self.enforce_sum or self.rc > 0):
                    allow |= m.m_chain
                if not self.enforce_sum or (self.rc == 0 and self.rdb == 0 and self.rox == 0):
                    allow |= m.m_eos
                if not allow.any():             # deadlock fallback
                    allow |= m.m_eos
            # never start more chains than the class permits
            if self.n_chains >= self.cap:
                allow &= ~m.m_chain
                if not allow.any():
                    allow |= m.m_eos
            return allow
        if s == E_PREFIX_OR_C:
            return m.m_prefix | (m.int_le(self.rc) if self.enforce_sum else m.m_int)
        if s == E_CC:
            return m.int_le(self.rc) if self.enforce_sum else m.m_int
        if s == E_CDB:
            return m.int_le(self.rdb) if self.enforce_sum else m.m_int
        if s == E_COX:
            return m.int_le(self.rox) if self.enforce_sum else m.m_int
        return m.m_eos

    def step(self, tok_id: int) -> None:
        m = self.masks
        s = self.stage
        val = int(m.int_value[tok_id]) if m.m_int[tok_id] else 0
        if tok_id == self.masks.vocab.eos_id:
            self.finished = True
            self.stage = E_DONE
            return
        if s == E_CAT:
            self.stage = E_CLASS
        elif s == E_CLASS:
            self.cap = int(m.class_cap[tok_id])   # per-class chain-count cap
            self.lipid_class = m.vocab.tokens[tok_id]   # for A1 signature lookup
            self.stage = E_MOD_OR_SUM
        elif s == E_MOD_OR_SUM:
            # stay until <SUM> is emitted (allows zero-or-more modifier tokens)
            if tok_id == m.vocab.sum_id:
                self.stage = E_TC
            elif m.m_mod[tok_id]:
                self.modifier = m.vocab.tokens[tok_id]   # for A1 signature lookup
        elif s == E_TC:
            self.tc = val; self.stage = E_TDB
        elif s == E_TDB:
            self.tdb = val; self.stage = E_TOX
        elif s == E_TOX:
            self.tox = val
            self.rc, self.rdb, self.rox = self.tc, self.tdb, self.tox
            self.stage = E_CHAIN_OR_EOS
        elif s == E_CHAIN_OR_EOS:
            if tok_id == m.vocab.chain_id:
                self.n_chains += 1; self.stage = E_PREFIX_OR_C
        elif s == E_PREFIX_OR_C:
            if m.m_int[tok_id]:
                self.rc -= val; self.stage = E_CDB
            else:
                self.stage = E_CC     # consumed a prefix
        elif s == E_CC:
            self.rc -= val; self.stage = E_CDB
        elif s == E_CDB:
            self.rdb -= val; self.stage = E_COX
        elif s == E_COX:
            self.rox -= val; self.stage = E_CHAIN_OR_EOS


def new_state(masks: GrammarMasks, enforce_sum: bool = True,
              mass_ctx: "MassCtx | None" = None,
              force_cat_id: int | None = None,
              force_class_id: int | None = None) -> GrammarState:
    return GrammarState(masks, enforce_sum=enforce_sum, mass_ctx=mass_ctx,
                        force_cat_id=force_cat_id, force_class_id=force_class_id)
