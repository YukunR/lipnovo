"""Build the token vocabulary and fit the per-class mass model.

Scans train+val+test ``label.target_tokens`` to build the vocab, and fits the
composition->neutral-mass linear model from training rows that have a parseable
``formula``.

Usage::

    python scripts/00_build_vocab.py --config configs/baseline.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Make ``src`` importable when run as a script.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config, iter_jsonl                       # noqa: E402
from lipnovo.data.vocab import build_vocab                              # noqa: E402
from lipnovo.data.targets import parse_tokens                          # noqa: E402
from lipnovo.chem.lipid_mass import (                                   # noqa: E402
    neutral_mass_from_formula, fit_mass_model, signature_key, CH2, H2, OXY,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--limit", type=int, default=None,
                    help="limit records per split (debugging)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    curated = Path(cfg["data"]["curated_dir"])

    splits = {s: curated / f"{s}.jsonl" for s in ("train", "val", "test")}

    # --- vocab from all splits -------------------------------------------
    def all_token_seqs():
        for s, path in splits.items():
            for rec in iter_jsonl(path, limit=args.limit):
                tt = (rec.get("label") or {}).get("target_tokens") or []
                if tt:
                    yield tt

    print("Scanning target_tokens for vocab ...")
    vocab = build_vocab(all_token_seqs())
    vocab.save(cfg["data"]["vocab_path"])
    print(f"Vocab size: {len(vocab)}  (saved to {cfg['data']['vocab_path']})")
    print(f"  categories ({len(vocab.role_category)}): {sorted(vocab.role_category)}")
    print(f"  classes    ({len(vocab.role_class)}): {sorted(vocab.role_class)}")
    print(f"  modifiers  ({len(vocab.role_modifier)}): {sorted(vocab.role_modifier)}")
    print(f"  prefixes   ({len(vocab.role_chain_prefix)}): {sorted(vocab.role_chain_prefix)}")
    print(f"  int tokens ({len(vocab.role_int)}): "
          f"{min(map(int, vocab.role_int))}..{max(map(int, vocab.role_int))}")

    # --- mass model from train rows --------------------------------------
    print("\nFitting per-class mass model from train formulas ...")
    rows = []
    n_seen = n_used = 0
    for rec in iter_jsonl(splits["train"], limit=args.limit):
        n_seen += 1
        lab = rec.get("label") or {}
        tt = lab.get("target_tokens") or []
        mass = neutral_mass_from_formula(rec.get("formula"))
        if mass is None or not tt:
            continue
        comp = parse_tokens(tt)
        if not comp.ok or comp.total_c is None or not comp.lipid_class:
            continue
        sig = signature_key(comp.lipid_class, comp.modifier, len(comp.chains))
        rows.append((sig, comp.total_c, comp.total_db or 0,
                     comp.total_ox or 0, comp.n_ether, comp.n_plasm, mass))
        n_used += 1

    model = fit_mass_model(rows)
    out = Path(cfg["data"]["class_mass_path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    import json
    out.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(f"Mass model fit on {n_used}/{n_seen} train rows; "
          f"{len(model['classes'])} per-class + {len(model['signatures'])} signature models.")
    g = model["global"]
    print(f"  global coef [const,C,DB,Ox,ether,plasm] = "
          f"[{g[0]:.2f}, {g[1]:.4f}, {g[2]:.4f}, {g[3]:.4f}, {g[4]:.3f}, {g[5]:.3f}]")
    print(f"  (physical reference: C=+{CH2:.4f}, DB=-{H2:.4f}, O=+{OXY:.4f})")
    print(f"Saved mass model to {out}")


if __name__ == "__main__":
    main()
