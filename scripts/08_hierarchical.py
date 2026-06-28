"""C3 entry point: confidence-gated hierarchical reporting.

Two modes:
  * from an existing decode dump (CPU, fast):
      python scripts/08_hierarchical.py --config <cfg> --dump <val_preds.json> \
          --confidence runs/<model>_confidence/confidence.pt
  * decode a checkpoint first (writes the dump), then report:
      python scripts/08_hierarchical.py --config <cfg> --ckpt runs/<m>/best.pt \
          --split val --mass-constrain-sum --confidence <...>/confidence.pt \
          --dump runs/<m>/val_preds.json

Reports, per label-source group, the flat class/species/molecular accuracy and,
for several confidence operating points, the tier distribution + accuracy at the
assigned tier (usable precision).
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config                       # noqa: E402
from lipnovo.hierarchical import hierarchical_report, print_hierarchical  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp-exact.yaml")
    ap.add_argument("--confidence", required=True, help="confidence.pt")
    ap.add_argument("--dump", default=None, help="decode dump json (load or write)")
    ap.add_argument("--ckpt", default=None, help="decode this ckpt to build the dump")
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--mass-constrain-sum", dest="mass_constrain_sum", action="store_true")
    ap.add_argument("--adduct-mode", default=None, choices=["single", "enumerate"])
    ap.add_argument("--adduct-known", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mass_constrain_sum:
        cfg["decode"]["mass_constrain_sum"] = True
    if args.adduct_mode is not None:
        cfg["decode"]["adduct_mode"] = args.adduct_mode

    if args.ckpt:
        from lipnovo.evaluate import evaluate  # decodes + dumps (GPU)
        assert args.dump, "--dump path required when decoding a --ckpt"
        evaluate(cfg, args.ckpt, args.split, "cuda", dump_path=args.dump,
                 adduct_known=args.adduct_known)
    records = json.loads(Path(args.dump).read_text())

    # overall + per label-source group
    groups = defaultdict(list)
    for r in records:
        groups[r.get("label_source", "all")].append(r)
    print_hierarchical(hierarchical_report(records, args.confidence, device=args.device), "all")
    for g in sorted(groups):
        if len(groups[g]) >= 50:
            print_hierarchical(hierarchical_report(groups[g], args.confidence,
                                                   device=args.device), g)


if __name__ == "__main__":
    main()
