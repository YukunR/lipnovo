"""Entry point: evaluate a checkpoint on a split.

Usage::

    python scripts/03_evaluate.py --ckpt runs/baseline/best.pt --split val
    python scripts/03_evaluate.py --ckpt runs/baseline/best.pt --split val \
        --dump runs/confidence/val_preds.json
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config              # noqa: E402
from lipnovo.evaluate import evaluate, print_report  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dump", default=None, help="dump per-prediction records for confidence training")
    ap.add_argument("--no-enforce-sum", action="store_true")
    ap.add_argument("--adduct-known", action="store_true",
                    help="oracle: feed the true adduct instead of inferring it")
    ap.add_argument("--mass-constrain-sum", dest="mass_constrain_sum",
                    action="store_true", help="A1: hard-constrain <SUM> by precursor mass")
    ap.add_argument("--adduct-mode", default=None, choices=["single", "enumerate"],
                    help="override decode.adduct_mode")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mass_constrain_sum:
        cfg["decode"]["mass_constrain_sum"] = True
    if args.adduct_mode is not None:
        cfg["decode"]["adduct_mode"] = args.adduct_mode
    report = evaluate(cfg, args.ckpt, args.split, args.device, args.limit,
                      dump_path=args.dump, enforce_sum=not args.no_enforce_sum,
                      adduct_known=args.adduct_known)
    print_report(report)


if __name__ == "__main__":
    main()
