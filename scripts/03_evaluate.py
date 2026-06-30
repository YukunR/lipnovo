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
    ap.add_argument("--mass-constrain-class", dest="mass_constrain_class",
                    action="store_true",
                    help="A1 ext: prune mass-infeasible classes at the class step")
    ap.add_argument("--adduct-mode", default=None, choices=["single", "enumerate"],
                    help="override decode.adduct_mode")
    ap.add_argument("--seen-breakdown", dest="seen_breakdown", action="store_true",
                    help="split each cohort into train-seen vs novel (needs 09_build_seen_keys.py)")
    ap.add_argument("--novel-only", dest="novel_only", action="store_true",
                    help="restrict to the frozen novel benchmark (needs 10_build_novel_manifest.py)")
    ap.add_argument("--novel-key", dest="novel_key", default="mol",
                    choices=["mol", "sp"], help="which novelty to filter on for --novel-only")
    ap.add_argument("--frag-rerank", dest="frag_rerank", action="store_true",
                    help="A4.1: rerank beam candidates by chain fragment-ion evidence")
    ap.add_argument("--frag-rerank-weight", dest="frag_rerank_weight", type=float,
                    default=None, help="weight for the fragment rerank bonus (default 0.5)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mass_constrain_sum:
        cfg["decode"]["mass_constrain_sum"] = True
    if args.mass_constrain_class:
        cfg["decode"]["mass_constrain_class"] = True
    if args.adduct_mode is not None:
        cfg["decode"]["adduct_mode"] = args.adduct_mode
    if args.frag_rerank:
        cfg["decode"]["frag_rerank"] = True
    if args.frag_rerank_weight is not None:
        cfg["decode"]["frag_rerank_weight"] = args.frag_rerank_weight
    report = evaluate(cfg, args.ckpt, args.split, args.device, args.limit,
                      dump_path=args.dump, enforce_sum=not args.no_enforce_sum,
                      adduct_known=args.adduct_known,
                      seen_breakdown=args.seen_breakdown,
                      novel_only=args.novel_only, novel_key=args.novel_key)
    print_report(report)


if __name__ == "__main__":
    main()
