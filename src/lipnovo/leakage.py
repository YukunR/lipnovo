"""Train-set composition memory, for leakage-honest evaluation.

The de-novo split is clean at the molecule level (no InChIKey overlap), but the
accuracy metrics key on ``species_key``/``molecular_key`` (class + composition),
and a large fraction of those compositions recur across the ~1.27M train rows.
A held-out spectrum whose composition was seen in training is effectively a
memorization test, not a generalization test.

This module builds the set of train ``species_key`` and ``molecular_key`` values
(over ALL train labels — the model saw in-silico + library + curated) and caches
them, so evaluation can tag each held-out sample as train-seen vs novel and break
out accuracy accordingly. ``curated/mol-novel`` is the honest headline.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .data.vocab import Vocab
from .data.targets import parse_tokens, Composition

CACHE_NAME = "train_seen_keys.json"
NOVEL_MANIFEST = "novel_manifest.json"
MANIFEST_VERSION = 1


def _sp_repr(comp: Composition) -> str:
    return repr(comp.species_key())


def _mol_repr(comp: Composition) -> str:
    return repr(comp.molecular_key())


def build_seen_keys(train_dir: str | Path, vocab: Vocab,
                    progress: bool = True) -> dict:
    """Parse every train target sequence into species/molecular keys.

    Returns ``{"species": [...], "molecular": [...], "n_train": N}`` where the
    lists are the unique ``repr()`` of each key (JSON-serializable, hashable).
    """
    train_dir = Path(train_dir)
    tokens = np.load(train_dir / "tokens.npy", mmap_mode="r")
    tok_off = np.load(train_dir / "tok_off.npy")
    n = len(tok_off) - 1
    vtok = vocab.tokens
    species: set[str] = set()
    molecular: set[str] = set()
    it = tqdm(range(n), desc="seen-keys") if progress else range(n)
    for i in it:
        ids = tokens[tok_off[i]:tok_off[i + 1]]
        comp = parse_tokens([vtok[int(t)] for t in ids])
        species.add(_sp_repr(comp))
        molecular.add(_mol_repr(comp))
    return {"species": sorted(species), "molecular": sorted(molecular),
            "n_train": n}


def write_cache(train_dir: str | Path, vocab: Vocab) -> Path:
    out = Path(train_dir) / CACHE_NAME
    payload = build_seen_keys(train_dir, vocab)
    out.write_text(json.dumps(payload), encoding="utf-8")
    return out


def load_seen_sets(train_dir: str | Path) -> tuple[set[str], set[str]] | None:
    """Load the cached (species_repr, molecular_repr) sets, or None if absent."""
    path = Path(train_dir) / CACHE_NAME
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return set(payload["species"]), set(payload["molecular"])


# --- versioned novel-molecule benchmark manifest ---------------------------
#
# `library/mol-novel` (and `*/sp-novel`) are the leakage-honest cohorts, but
# recomputing novelty per eval is slow and silently drifts if the train keys or
# vocab change. We freeze the novel ROW INDICES (per split, aligned to the shard
# row order = the dataset/loader order) into `<split>/novel_manifest.json`, stamped
# with hashes of the train seen-key cache and the vocab so a stale manifest is
# detected instead of silently scoring the wrong rows.


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def train_keys_hash(train_dir: str | Path) -> str:
    """sha1 of the train seen-key cache (detects any change to the train keys)."""
    return _sha1((Path(train_dir) / CACHE_NAME).read_text(encoding="utf-8"))


def vocab_hash(vocab: Vocab) -> str:
    return _sha1(" ".join(vocab.tokens))


def build_novel_manifest(proc: str | Path, split: str, vocab: Vocab,
                         progress: bool = True) -> dict:
    """Freeze the novel-by-composition row indices for ``split``.

    A row is sp-novel / mol-novel if its gold ``species_key`` / ``molecular_key``
    is absent from the train seen-key cache. Indices are 0-based into the split's
    shard order (== ``LipidSpectraDataset`` order == the eval loader order with
    ``shuffle=False``), so eval can ``Subset`` directly.
    """
    proc = Path(proc)
    train_dir = proc / "train"
    seen = load_seen_sets(train_dir)
    if seen is None:
        raise FileNotFoundError(
            f"seen-key cache not found at {train_dir/CACHE_NAME}; "
            "run scripts/09_build_seen_keys.py first")
    sp_seen, mol_seen = seen
    split_dir = proc / split
    tokens = np.load(split_dir / "tokens.npy", mmap_mode="r")
    tok_off = np.load(split_dir / "tok_off.npy")
    n = len(tok_off) - 1
    vtok = vocab.tokens
    sp_novel: list[int] = []
    mol_novel: list[int] = []
    it = tqdm(range(n), desc=f"novel:{split}") if progress else range(n)
    for i in it:
        ids = tokens[tok_off[i]:tok_off[i + 1]]
        comp = parse_tokens([vtok[int(t)] for t in ids])
        if _sp_repr(comp) not in sp_seen:
            sp_novel.append(i)
        if _mol_repr(comp) not in mol_seen:
            mol_novel.append(i)
    return {
        "version": MANIFEST_VERSION,
        "split": split,
        "n_rows": n,
        "train_keys_hash": train_keys_hash(train_dir),
        "vocab_hash": vocab_hash(vocab),
        "sp_novel_rows": sp_novel,
        "mol_novel_rows": mol_novel,
    }


def write_novel_manifest(proc: str | Path, split: str, vocab: Vocab) -> Path:
    out = Path(proc) / split / NOVEL_MANIFEST
    out.write_text(json.dumps(build_novel_manifest(proc, split, vocab)),
                   encoding="utf-8")
    return out


def load_novel_manifest(proc: str | Path, split: str, vocab: Vocab | None = None,
                        check: bool = True) -> dict | None:
    """Load the novel manifest for ``split``; verify hashes against the current
    train keys + vocab when ``check`` and ``vocab`` are given (raises on drift)."""
    path = Path(proc) / split / NOVEL_MANIFEST
    if not path.exists():
        return None
    m = json.loads(path.read_text(encoding="utf-8"))
    if check and vocab is not None:
        th = train_keys_hash(Path(proc) / "train")
        vh = vocab_hash(vocab)
        if m.get("train_keys_hash") != th or m.get("vocab_hash") != vh:
            raise ValueError(
                f"{path} is stale (train keys or vocab changed since it was built); "
                "rebuild with scripts/10_build_novel_manifest.py")
    return m
