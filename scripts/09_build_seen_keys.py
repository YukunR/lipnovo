"""Build the train seen-key cache for leakage-honest evaluation.

Parses every train target into its ``species_key``/``molecular_key`` and caches
the unique sets to ``<processed_dir>/train/train_seen_keys.json``. Run once; then
``03_evaluate --seen-breakdown`` reports train-seen vs novel accuracy per cohort.

Usage::

    python scripts/09_build_seen_keys.py --config configs/v4-combo.yaml
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config        # noqa: E402
from lipnovo.data.vocab import Vocab         # noqa: E402
from lipnovo.leakage import write_cache      # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/v4-combo.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    train_dir = Path(cfg["data"]["processed_dir"]) / "train"
    out = write_cache(train_dir, vocab)
    payload = json.loads(out.read_text(encoding="utf-8"))
    print(f"wrote {out}: {len(payload['species'])} unique species_keys, "
          f"{len(payload['molecular'])} unique molecular_keys over "
          f"{payload['n_train']} train rows")


if __name__ == "__main__":
    main()
