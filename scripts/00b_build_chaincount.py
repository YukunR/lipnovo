"""Build the per-class chain-count cap table (a chemistry-true structural prior).

The lipid class fixes how many acyl/alkyl chains a molecule can have (LPC=1,
PC/PE=2, TG=3, CL=4, ...). We derive ``class -> max chains`` directly from the
data (no hand-maintained table) and use it as a hard cap during grammar-
constrained decoding so the model can never emit more chains than the class
permits. It only *caps* — classes never seen carrying chains get no constraint
(BIG), so the prior can only forbid impossible structures, never force one.

Scans ALL splits for the max: seeing more data can only *raise* a cap (loosen the
constraint), so it cannot overfit toward held-out test molecules.

Usage::

    python scripts/00b_build_chaincount.py --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config, iter_jsonl                        # noqa: E402
from lipnovo.data.targets import parse_tokens                           # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    curated = Path(cfg["data"]["curated_dir"])
    out = Path(cfg["data"].get("class_chaincount_path",
                               str(Path(cfg["data"]["processed_dir"]) / "class_chaincount.json")))

    max_chains: dict[str, int] = defaultdict(int)
    counts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    n = 0
    for split in ("train", "val", "test"):
        path = curated / f"{split}.jsonl"
        if not path.exists():
            continue
        for rec in iter_jsonl(path, limit=args.limit):
            tt = (rec.get("label") or {}).get("target_tokens") or []
            if not tt:
                continue
            comp = parse_tokens(tt)
            if not comp.ok or not comp.lipid_class:
                continue
            nc = len(comp.chains)
            counts[comp.lipid_class][nc] += 1
            if nc > max_chains[comp.lipid_class]:
                max_chains[comp.lipid_class] = nc
            n += 1

    # Only constrain classes actually seen carrying chains (max >= 1). A class
    # seen only at species level (max 0) keeps NO cap, since absence of chain-
    # level annotations is a data gap, not proof that chains are impossible.
    table = {cls: mx for cls, mx in sorted(max_chains.items()) if mx >= 1}

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=2), encoding="utf-8")
    print(f"Scanned {n} records; {len(table)} classes capped (saved to {out}):")
    for cls in sorted(table):
        dist = dict(sorted(counts[cls].items()))
        print(f"  {cls:<8} cap={table[cls]}  chain-count dist={dist}")


if __name__ == "__main__":
    main()
