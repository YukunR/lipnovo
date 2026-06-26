"""Entry point: train + calibrate the confidence head.

Prerequisite: dump val predictions first, e.g.::

    python scripts/03_evaluate.py --ckpt runs/baseline/best.pt --split val \
        --dump runs/confidence/val_preds.json

Then::

    python scripts/04_train_confidence.py --dump runs/confidence/val_preds.json
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config                          # noqa: E402
from lipnovo.train_confidence import train_confidence, print_summary  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--dump", required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    cfg = load_config(args.config)
    summary = train_confidence(cfg, args.dump, args.device)
    print_summary(summary)


if __name__ == "__main__":
    main()
