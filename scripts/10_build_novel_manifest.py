"""Build the frozen novel-molecule benchmark manifest for leakage-honest eval.

For each split, freezes the row indices whose gold ``species_key`` / ``molecular_key``
is NOT in the train seen-key cache (novel = true generalization). The manifest is
stamped with hashes of the train keys + vocab so a stale manifest is detected rather
than silently scoring the wrong rows. ``03_evaluate --novel-only`` then restricts to
``mol_novel_rows`` (the honest benchmark; e.g. library/mol-novel ~2111 rows on val).

Run after scripts/09_build_seen_keys.py. Usage::

    python scripts/10_build_novel_manifest.py --config configs/v4-combo.yaml --splits val test
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config            # noqa: E402
from lipnovo.data.vocab import Vocab             # noqa: E402
from lipnovo.leakage import write_novel_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4-combo.yaml")
    ap.add_argument("--splits", nargs="+", default=["val"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    for split in args.splits:
        out = write_novel_manifest(proc, split, vocab)
        m = json.loads(out.read_text(encoding="utf-8"))
        print(f"wrote {out}: {m['n_rows']} rows, "
              f"{len(m['sp_novel_rows'])} sp-novel, "
              f"{len(m['mol_novel_rows'])} mol-novel "
              f"(train_keys_hash {m['train_keys_hash'][:8]}, "
              f"vocab_hash {m['vocab_hash'][:8]})")


if __name__ == "__main__":
    main()
