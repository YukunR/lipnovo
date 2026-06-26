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

from dataclasses import dataclass, field

import numpy as np

from ..data.vocab import Vocab

# expectation stages
E_CAT, E_CLASS, E_MOD_OR_SUM, E_TC, E_TDB, E_TOX, \
    E_CHAIN_OR_EOS, E_PREFIX_OR_C, E_CC, E_CDB, E_COX, E_DONE = range(12)


class GrammarMasks:
    """Precomputed role masks for a vocabulary (numpy bool over vocab size)."""

    def __init__(self, vocab: Vocab) -> None:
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

    def int_le(self, r: int) -> np.ndarray:
        """Mask of integer tokens with value <= r."""
        return self.m_int & (self.int_value <= max(r, 0))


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
    finished: bool = False
    enforce_sum: bool = True

    def clone(self) -> "GrammarState":
        return GrammarState(self.masks, self.stage, self.tc, self.tdb, self.tox,
                            self.rc, self.rdb, self.rox, self.n_chains,
                            self.finished, self.enforce_sum)

    def allowed(self) -> np.ndarray:
        m = self.masks
        s = self.stage
        if s == E_CAT:
            return m.m_cat
        if s == E_CLASS:
            return m.m_class
        if s == E_MOD_OR_SUM:
            return m.m_mod | m.m_sum | m.m_eos   # <EOS> here = class-level label
        if s in (E_TC, E_TDB, E_TOX):
            return m.m_int                      # totals unconstrained
        if s == E_CHAIN_OR_EOS:
            allow = np.zeros(m.V, dtype=bool)
            if self.n_chains == 0:
                allow |= m.m_chain | m.m_eos    # species-level may end here
            else:
                if not self.enforce_sum or self.rc > 0:
                    allow |= m.m_chain
                if not self.enforce_sum or (self.rc == 0 and self.rdb == 0 and self.rox == 0):
                    allow |= m.m_eos
                if not allow.any():             # deadlock fallback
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
            self.stage = E_MOD_OR_SUM
        elif s == E_MOD_OR_SUM:
            # stay until <SUM> is emitted (allows zero-or-more modifier tokens)
            if tok_id == m.vocab.sum_id:
                self.stage = E_TC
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


def new_state(masks: GrammarMasks, enforce_sum: bool = True) -> GrammarState:
    return GrammarState(masks, enforce_sum=enforce_sum)
