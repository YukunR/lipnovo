"""Entry point: train the LipNovo model.

Usage::

    python scripts/02_train.py --config configs/baseline.yaml
    python scripts/02_train.py --max-steps 300                 # quick smoke run
    python scripts/02_train.py --resume runs/baseline/last.pt  # resume a run (full state)
    python scripts/02_train.py --init-from runs/arch-v2-phaseB/last.pt  # warm start: weights only
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config            # noqa: E402
from lipnovo.train import train, train_grpo      # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--mode", default="ce", choices=["ce", "grpo"],
                    help="ce = teacher-forced training (default); grpo = sequence-level RL fine-tune")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", default=None, help="checkpoint: restore FULL state (optimizer/LR/step)")
    ap.add_argument("--init-from", default=None,
                    help="checkpoint: warm start from WEIGHTS ONLY (fresh optimizer + LR schedule)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    runner = train_grpo if args.mode == "grpo" else train
    runner(cfg, max_steps=args.max_steps, device=args.device,
           resume=args.resume, init_from=args.init_from)


if __name__ == "__main__":
    main()
