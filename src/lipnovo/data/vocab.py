"""Token vocabulary for lipid target sequences, derived directly from the data.

The curated records carry a pre-tokenised target under ``label.target_tokens``,
e.g.::

    ["GP", "PE", "<SUM>", "40", "6", "0",
     "<CHAIN>", "18", "1", "0", "<CHAIN>", "22", "5", "0", "<EOS>"]

Grammar (verified against the curated files)::

    category, class, (opt class-modifier), <SUM>, C, DB, Ox,
        ( <CHAIN>, (opt chain-prefix), C, DB, Ox )*, <EOS>

We do **not** use ``LipidDatabase/utils/tokenize.py`` (it is a stale variant that
does not match the curated files). Instead we scan the data and bucket tokens by
the positional role in which they appear, so the decoder grammar and the
sum-consistency loss can be driven by these role sets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

# Reserved special tokens (fixed ids at the front).
PAD = "<PAD>"
BOS = "<BOS>"
EOS = "<EOS>"
UNK = "<UNK>"
SUM = "<SUM>"
CHAIN = "<CHAIN>"

SPECIALS = [PAD, BOS, EOS, UNK, SUM, CHAIN]


def _is_int_token(tok: str) -> bool:
    return tok.isdigit()


@dataclass
class Vocab:
    """Bidirectional token<->id map plus positional role sets."""

    tokens: list[str]                       # id -> token
    role_category: set[str] = field(default_factory=set)
    role_class: set[str] = field(default_factory=set)
    role_modifier: set[str] = field(default_factory=set)
    role_chain_prefix: set[str] = field(default_factory=set)
    role_int: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.stoi = {t: i for i, t in enumerate(self.tokens)}
        # numeric value for every integer token id (others -> 0)
        self.int_value = [0] * len(self.tokens)
        for t in self.role_int:
            self.int_value[self.stoi[t]] = int(t)

    # -- ids ----------------------------------------------------------------
    @property
    def pad_id(self) -> int: return self.stoi[PAD]
    @property
    def bos_id(self) -> int: return self.stoi[BOS]
    @property
    def eos_id(self) -> int: return self.stoi[EOS]
    @property
    def unk_id(self) -> int: return self.stoi[UNK]
    @property
    def sum_id(self) -> int: return self.stoi[SUM]
    @property
    def chain_id(self) -> int: return self.stoi[CHAIN]

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, toks: Iterable[str]) -> list[int]:
        s = self.stoi
        unk = s[UNK]
        return [s.get(t, unk) for t in toks]

    def decode(self, ids: Iterable[int]) -> list[str]:
        return [self.tokens[i] for i in ids]

    def id_set(self, toks: Iterable[str]) -> set[int]:
        return {self.stoi[t] for t in toks if t in self.stoi}

    # -- io -----------------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "tokens": self.tokens,
            "roles": {
                "category": sorted(self.role_category),
                "class": sorted(self.role_class),
                "modifier": sorted(self.role_modifier),
                "chain_prefix": sorted(self.role_chain_prefix),
                "int": sorted(self.role_int, key=int),
            },
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        r = d["roles"]
        return cls(
            tokens=d["tokens"],
            role_category=set(r["category"]),
            role_class=set(r["class"]),
            role_modifier=set(r["modifier"]),
            role_chain_prefix=set(r["chain_prefix"]),
            role_int=set(r["int"]),
        )


def build_vocab(token_seqs: Iterable[list[str]]) -> Vocab:
    """Build a :class:`Vocab` from an iterable of target-token sequences.

    Roles are inferred positionally: index 0 -> category, index 1 -> class,
    a non-``<SUM>`` token at index 2 -> modifier, a non-integer token directly
    after ``<CHAIN>`` -> chain prefix, and any all-digit token -> integer.
    """
    category: set[str] = set()
    klass: set[str] = set()
    modifier: set[str] = set()
    chain_prefix: set[str] = set()
    ints: set[str] = set()
    others: set[str] = set()

    for toks in token_seqs:
        if not toks:
            continue
        category.add(toks[0])
        if len(toks) > 1:
            klass.add(toks[1])
        if len(toks) > 2 and toks[2] not in SPECIALS and not _is_int_token(toks[2]):
            modifier.add(toks[2])
        for i, t in enumerate(toks):
            if _is_int_token(t):
                ints.add(t)
            elif t not in SPECIALS:
                others.add(t)
            if t == CHAIN and i + 1 < len(toks) and not _is_int_token(toks[i + 1]):
                chain_prefix.add(toks[i + 1])

    # The modifier slot and chain-prefix slot may overlap (e.g. "O", "O-").
    # Any non-special, non-int token that is not a category/class is a modifier
    # or prefix; keep the positional assignment above and fold leftovers in.
    leftover = others - category - klass - modifier - chain_prefix
    modifier |= leftover

    # Assemble id list: specials first, then categories, classes, modifiers,
    # chain prefixes, then integers sorted numerically. Deduplicate while
    # keeping a stable, human-readable order.
    ordered: list[str] = list(SPECIALS)
    seen = set(ordered)

    def _extend(items: Iterable[str]) -> None:
        for t in items:
            if t not in seen:
                ordered.append(t)
                seen.add(t)

    _extend(sorted(category))
    _extend(sorted(klass))
    _extend(sorted(modifier))
    _extend(sorted(chain_prefix))
    _extend(sorted(ints, key=int))

    return Vocab(
        tokens=ordered,
        role_category=category,
        role_class=klass,
        role_modifier=modifier,
        role_chain_prefix=chain_prefix,
        role_int=ints,
    )
