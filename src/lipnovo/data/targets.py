"""Parse a lipid target-token sequence into a structured composition.

The grammar (verified against the curated files)::

    category, class, (opt modifier), <SUM>, C, DB, Ox,
        ( <CHAIN>, (opt prefix), C, DB, Ox )*, <EOS>

This is shared by vocab building, mass-model fitting, metrics, and the mass
features used for decode-time reranking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .vocab import SUM, CHAIN, EOS, BOS, PAD


@dataclass
class ChainComp:
    carbons: int
    db: int
    oxygens: int
    prefix: Optional[str] = None


@dataclass
class Composition:
    category: Optional[str] = None
    lipid_class: Optional[str] = None
    modifier: Optional[str] = None
    total_c: Optional[int] = None
    total_db: Optional[int] = None
    total_ox: Optional[int] = None
    chains: list[ChainComp] = field(default_factory=list)
    ok: bool = True                 # parsed without structural surprises

    @property
    def n_ether(self) -> int:
        return sum(1 for c in self.chains if c.prefix == "O-")

    @property
    def n_plasm(self) -> int:
        return sum(1 for c in self.chains if c.prefix == "P-")

    def species_key(self) -> tuple:
        """Class + summed composition (order-free, robust target)."""
        return (self.lipid_class, self.total_c, self.total_db, self.total_ox)

    def molecular_key(self) -> tuple:
        """Class + multiset of chains (sn-order ignored)."""
        chains = tuple(sorted((c.carbons, c.db, c.oxygens, c.prefix or "")
                              for c in self.chains))
        return (self.lipid_class, chains)


def _to_int(tok: str) -> Optional[int]:
    return int(tok) if tok.isdigit() else None


# role codes for sum-consistency (aligned to the target token sequence)
ROLE_NONE, ROLE_TC, ROLE_TDB, ROLE_TOX, ROLE_CC, ROLE_CDB, ROLE_COX = range(7)


def role_codes(toks: list[str]) -> list[int]:
    """Tag each token position with its grammatical integer role.

    Returns a list aligned with ``toks`` where total/chain C/DB/Ox integer slots
    carry ``ROLE_*`` codes and everything else is ``ROLE_NONE``. Used by the
    sum-consistency loss to locate the integers that must balance.
    """
    codes = [ROLE_NONE] * len(toks)
    stage = "cat"
    for i, t in enumerate(toks):
        if t == SUM:
            stage = "tc"
        elif t == CHAIN:
            stage = "cprefix"
        elif _to_int(t) is not None:
            if stage == "tc":
                codes[i] = ROLE_TC; stage = "tdb"
            elif stage == "tdb":
                codes[i] = ROLE_TDB; stage = "tox"
            elif stage == "tox":
                codes[i] = ROLE_TOX; stage = "chain_or_eos"
            elif stage in ("cprefix", "cc"):
                codes[i] = ROLE_CC; stage = "cdb"
            elif stage == "cdb":
                codes[i] = ROLE_CDB; stage = "cox"
            elif stage == "cox":
                codes[i] = ROLE_COX; stage = "chain_or_eos"
        # non-int token in cprefix stage = chain prefix; stay expecting C
        elif stage == "cprefix":
            stage = "cc"
    return codes


def parse_tokens(toks: list[str]) -> Composition:
    toks = [t for t in toks if t not in (BOS, PAD)]
    if toks and toks[-1] == EOS:
        toks = toks[:-1]
    comp = Composition()
    if not toks:
        comp.ok = False
        return comp

    i = 0
    comp.category = toks[i]; i += 1
    if i < len(toks):
        comp.lipid_class = toks[i]; i += 1
    # optional modifier before <SUM>
    if i < len(toks) and toks[i] != SUM and _to_int(toks[i]) is None and toks[i] != CHAIN:
        comp.modifier = toks[i]; i += 1
    # <SUM> C DB Ox
    if i < len(toks) and toks[i] == SUM:
        i += 1
        vals = []
        while i < len(toks) and _to_int(toks[i]) is not None and len(vals) < 3:
            vals.append(int(toks[i])); i += 1
        if len(vals) >= 1: comp.total_c = vals[0]
        if len(vals) >= 2: comp.total_db = vals[1]
        comp.total_ox = vals[2] if len(vals) >= 3 else 0
    else:
        comp.ok = False
    # chains
    while i < len(toks) and toks[i] == CHAIN:
        i += 1
        prefix = None
        if i < len(toks) and _to_int(toks[i]) is None and toks[i] != CHAIN:
            prefix = toks[i]; i += 1
        vals = []
        while i < len(toks) and _to_int(toks[i]) is not None and len(vals) < 3:
            vals.append(int(toks[i])); i += 1
        if len(vals) >= 2:
            comp.chains.append(ChainComp(
                carbons=vals[0], db=vals[1],
                oxygens=vals[2] if len(vals) >= 3 else 0, prefix=prefix))
        else:
            comp.ok = False
            break
    return comp
