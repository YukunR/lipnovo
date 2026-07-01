"""Canonical global class ontology (v5).

v4 indexed every per-class tensor (class-prior head, ``class_vocab_ids``, the
CAR-FA margin) through each split's own ``meta["classes"]`` — but the train and
val legends differ in BOTH order and membership, a silent source of cross-split
index bugs. v5 instead uses ONE canonical global ontology derived from the
**predefined vocab class inventory** (``vocab.role_class``, the fixed set of class
tokens the model can emit) — NOT a fresh scan of any split's labels, so it cannot
leak which classes appear in DEV/holdout/external test.

The ontology is a deterministic, content-hashed ordered class list. The hash is
saved into the checkpoint; a mismatch on load is an error. A split's local
``class_id`` is only ever mapped name->global via :func:`map_local_to_global` at
data-load time; no split's local order is used for a per-class tensor.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .data.vocab import Vocab

ONTOLOGY_NAME = "class_ontology.json"
ONTOLOGY_VERSION = 1


def ontology_hash(classes: list[str]) -> str:
    """Stable content hash of the ordered class list (detects any drift)."""
    return hashlib.sha1("\n".join(classes).encode("utf-8")).hexdigest()


def build_ontology(vocab: Vocab) -> dict:
    """Build the global ontology from the vocab's predefined class token set."""
    classes = sorted(vocab.role_class)
    return {"version": ONTOLOGY_VERSION, "classes": classes,
            "hash": ontology_hash(classes)}


def ontology_path(cfg: dict) -> Path:
    data = cfg.get("data", {})
    p = data.get("class_ontology_path")
    if p:
        return Path(p)
    return Path(data["vocab_path"]).parent / ONTOLOGY_NAME


def load_class_ontology(cfg: dict) -> dict | None:
    """Load + integrity-check the global ontology; add a name->id ``index``.

    Returns ``None`` if the file does not exist (caller decides whether that is
    fatal). Raises if the stored hash does not match the content.
    """
    path = ontology_path(cfg)
    if not path.exists():
        return None
    o = json.loads(path.read_text(encoding="utf-8"))
    if o.get("hash") != ontology_hash(o["classes"]):
        raise ValueError(f"{path}: ontology hash mismatch (corrupt or hand-edited)")
    o["index"] = {c: i for i, c in enumerate(o["classes"])}
    return o


def map_local_to_global(local_classes: list[str], ontology: dict) -> np.ndarray:
    """``g`` where ``g[local_id] = global_id`` for each split-local class.

    Raises if a split-local class is absent from the global ontology (that would
    mean the vocab/ontology is stale w.r.t. the data).
    """
    idx = ontology["index"]
    out = np.empty(len(local_classes), dtype=np.int64)
    for i, c in enumerate(local_classes):
        if c not in idx:
            raise KeyError(f"class {c!r} (split-local id {i}) not in global ontology")
        out[i] = idx[c]
    return out


def trainable_class_mask(train_dir: str | Path, train_classes: list[str],
                         ontology: dict) -> tuple[np.ndarray, np.ndarray]:
    """``(mask, counts)`` over the global ontology.

    ``mask[g]`` is True iff global class ``g`` has >=1 train sample; ``counts[g]``
    is its train row count. ``train_classes`` is the TRAIN split's local legend
    (``meta["classes"]``); ``class_id.npy`` is in that local order.

    Zero-train classes (``mask==False``) have an untrained head/query logit and
    MUST be masked at both train and decode (see plan); never an infinite
    inverse-frequency weight.
    """
    cid = np.load(Path(train_dir) / "class_id.npy")
    l2g = map_local_to_global(train_classes, ontology)
    n_global = len(ontology["classes"])
    counts = np.zeros(n_global, dtype=np.int64)
    local_counts = np.bincount(cid, minlength=len(train_classes))
    for local_id, n in enumerate(local_counts):
        counts[int(l2g[local_id])] += int(n)
    return counts > 0, counts
