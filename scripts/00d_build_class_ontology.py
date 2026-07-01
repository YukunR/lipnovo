"""Build the canonical global class ontology from the vocab (v5).

The ontology is derived from the predefined vocab class inventory
(``vocab.role_class``) — NOT from a scan of any split's labels — so it cannot
leak which classes appear in DEV/holdout/external test. It is a deterministic,
content-hashed ordered class list; the hash is later saved into the checkpoint
and validated on load.

Usage::

    python scripts/00d_build_class_ontology.py --config configs/v5-base.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config                       # noqa: E402
from lipnovo.data.vocab import Vocab                        # noqa: E402
from lipnovo.ontology import build_ontology, ontology_path, trainable_class_mask  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4-base.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    onto = build_ontology(vocab)

    out = ontology_path(cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(onto, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    print(f"  {len(onto['classes'])} classes  hash={onto['hash'][:12]}")
    print(f"  classes: {onto['classes']}")

    # Report the trainable-class mask (zero-train classes must be masked).
    train_dir = Path(cfg["data"]["processed_dir"]) / "train"
    meta = json.loads((train_dir / "meta.json").read_text(encoding="utf-8"))
    onto["index"] = {c: i for i, c in enumerate(onto["classes"])}
    mask, counts = trainable_class_mask(train_dir, meta["classes"], onto)
    untrained = [onto["classes"][g] for g in range(len(mask)) if not mask[g]]
    print(f"  trainable classes: {int(mask.sum())}/{len(mask)}")
    if untrained:
        print(f"  ZERO-TRAIN classes (must be masked at train+decode): {untrained}")
    else:
        print("  all ontology classes have >=1 train sample")


if __name__ == "__main__":
    main()
