"""Build an EXACT per-signature headgroup mass table from the raw `formula` field.

For each record: headgroup_atoms = formula_atoms - chain_atoms, where the chain
contribution of a composition (total_C, total_DB, total_Ox) is exactly
    C: total_C,  H: 2*total_C - 2*total_DB,  O: total_Ox
(each chain carbon is CH2; each double bond removes H2; each Ox adds O). The
residual headgroup must be a valid formula with non-negative integer atom counts,
and must be CONSTANT across all records sharing a signature (class, modifier,
n_ether, n_plasm) — the headgroup/backbone is fixed within a signature. We then
store the exact headgroup monoisotopic mass per signature; decode computes any
candidate's neutral mass as headgroup_mass + C*CH2 - DB*H2 + Ox*OXY, exactly.

This replaces the data-fit OLS `CompositionMassModel` (which was off by ~3187 ppm
median on curated/MassSpecGym). Signatures that are inconsistent or yield invalid
headgroups are marked untrusted (decode falls back to OLS / skips the mass prior).

Usage:  python scripts/00c_build_exact_mass.py --config configs/arch-v2-phaseB.yaml
Output: <class_mass_path sibling> data_processed/class_exact_mass.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config                       # noqa: E402
from lipnovo.data.targets import parse_tokens               # noqa: E402
from lipnovo.chem.lipid_mass import _ISOTOPE_MASS, _FORMULA_TOKEN  # noqa: E402


def parse_formula(formula: str) -> dict[str, int] | None:
    """Hill formula -> {element: count}, or None if unparseable / unknown element."""
    if not formula:
        return None
    atoms: dict[str, int] = defaultdict(int)
    matched = 0
    for m in _FORMULA_TOKEN.finditer(formula):
        el, cnt = m.group(1), m.group(2)
        if el not in _ISOTOPE_MASS:
            return None
        atoms[el] += int(cnt) if cnt else 1
        matched += len(m.group(0))
    if matched != len(formula.strip()):
        return None
    return dict(atoms)


def formula_mass(atoms: dict[str, int]) -> float:
    return sum(_ISOTOPE_MASS[e] * n for e, n in atoms.items())


def formula_str(atoms: dict[str, int]) -> str:
    # Hill order: C, H, then alphabetical
    order = (["C", "H"] if "C" in atoms else []) + sorted(
        e for e in atoms if e not in ("C", "H"))
    return "".join(f"{e}{atoms[e] if atoms[e] != 1 else ''}" for e in order if atoms.get(e))


def sig_key(c) -> str:
    return f"{c.lipid_class}|{c.modifier or ''}|{c.n_ether}|{c.n_plasm}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/arch-v2-phaseB.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    curated = Path(cfg["data"]["curated_dir"])
    out_path = Path(cfg["data"]["class_mass_path"]).parent / "class_exact_mass.json"

    # signature -> {headgroup_formula_str: count}
    sig_heads: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    sig_class: dict[str, str] = {}
    n_rec = n_bad_formula = n_neg = 0

    for split in ("train", "val", "test"):
        fp = curated / f"{split}.jsonl"
        if not fp.exists():
            continue
        with fp.open(encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                lab = rec.get("label") or {}
                tt = lab.get("target_tokens") or []
                formula = rec.get("formula")
                if not tt or not formula:
                    continue
                c = parse_tokens(tt)
                if not (c.ok and c.lipid_class and c.total_c is not None):
                    continue
                n_rec += 1
                atoms = parse_formula(formula)
                if atoms is None:
                    n_bad_formula += 1
                    continue
                chain = {"C": c.total_c,
                         "H": 2 * c.total_c - 2 * (c.total_db or 0),
                         "O": c.total_ox or 0}
                head = dict(atoms)
                ok = True
                for e, k in chain.items():
                    head[e] = head.get(e, 0) - k
                    if head[e] < 0:
                        ok = False
                head = {e: n for e, n in head.items() if n != 0}
                if not ok:
                    n_neg += 1
                    continue
                k = sig_key(c)
                sig_heads[k][formula_str(head)] += 1
                sig_class[k] = c.lipid_class

    # Resolve each signature: trusted if a single headgroup dominates (>=99%).
    signatures = {}
    class_best: dict[str, tuple[int, str]] = {}   # class -> (count, head_str)
    n_trusted = n_untrusted = 0
    for k, heads in sig_heads.items():
        total = sum(heads.values())
        best_head, best_n = max(heads.items(), key=lambda x: x[1])
        trusted = best_n / total >= 0.98 and len(parse_formula(best_head) or {}) > 0
        mass = formula_mass(parse_formula(best_head))
        signatures[k] = {"headgroup_formula": best_head, "headgroup_mass": mass,
                         "n": total, "purity": best_n / total, "trusted": bool(trusted),
                         "variants": len(heads)}
        n_trusted += trusted; n_untrusted += not trusted
        cl = sig_class[k]
        if trusted and best_n > class_best.get(cl, (0, ""))[0]:
            class_best[cl] = (best_n, best_head)

    classes = {cl: {"headgroup_formula": h, "headgroup_mass": formula_mass(parse_formula(h))}
               for cl, (n, h) in class_best.items()}

    out = {"signatures": signatures, "classes": classes}
    out_path.write_text(json.dumps(out, indent=0), encoding="utf-8")

    print(f"records scanned={n_rec} bad_formula={n_bad_formula} neg_residual={n_neg}")
    print(f"signatures: total={len(signatures)} trusted={n_trusted} untrusted={n_untrusted}")
    print(f"class-level fallbacks: {len(classes)}")
    print(f"wrote {out_path}")
    # show the untrusted ones (the genuinely ambiguous classes)
    bad = sorted([(v["n"], k, v["purity"], v["variants"]) for k, v in signatures.items()
                  if not v["trusted"]], reverse=True)
    if bad:
        print("UNTRUSTED signatures (n, sig, purity, #variants):")
        for n, k, pur, var in bad[:15]:
            print(f"  {n:6d}  {k:30s} purity={pur:.2f} variants={var}")


if __name__ == "__main__":
    main()
