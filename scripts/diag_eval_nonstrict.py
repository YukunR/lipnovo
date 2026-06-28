"""DIAGNOSTIC (UPDATE 4): eval a checkpoint with a NON-STRICT load so an A2-era
checkpoint (no slot_emb) loads into the current slot-aware model. slot_emb is
zero-init and only used on the paired path, so single-mode eval is unaffected.

Usage:
  python scripts/diag_eval_nonstrict.py --config configs/diag_a2_pairs.yaml \
      --ckpt runs/arch-v2-phaseA2/best.pt --split val
"""
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402

# make load_state_dict tolerant of missing/extra keys (slot_emb) for this process
_orig = torch.nn.Module.load_state_dict
def _nonstrict(self, sd, strict=True, assign=False):
    missing, unexpected = _orig(self, sd, strict=False)
    if missing or unexpected:
        print(f"[nonstrict-load] missing={list(missing)} unexpected={list(unexpected)}")
    return missing, unexpected
torch.nn.Module.load_state_dict = _nonstrict

from lipnovo.utils import load_config              # noqa: E402
from lipnovo.evaluate import evaluate, print_report  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--adduct-known", action="store_true")
    ap.add_argument("--mass-constrain-sum", dest="mass_constrain_sum", action="store_true")
    ap.add_argument("--adduct-mode", default=None, choices=["single", "enumerate"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mass_constrain_sum:
        cfg["decode"]["mass_constrain_sum"] = True
    if args.adduct_mode is not None:
        cfg["decode"]["adduct_mode"] = args.adduct_mode
    print_report(evaluate(cfg, args.ckpt, args.split, args.device,
                          adduct_known=args.adduct_known))


if __name__ == "__main__":
    main()
