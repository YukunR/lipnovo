"""Build an EXACT per-signature headgroup mass table from the raw `formula` field.

For each record: headgroup_atoms = formula_atoms - chain_atoms, where the chain
contribution of a composition (total_C, total_DB, total_Ox) is exactly
    C: total_C,  H: 2*total_C - 2*total_DB,  O: total_Ox
(each chain carbon is CH2; each double bond removes H2; each Ox adds O). The
residual headgroup is the whole molecule minus this idealized acyclic-chain set;
for a fixed signature (class, modifier, n_ether, n_plasm) it is CONSTANT and we
store its exact monoisotopic mass. Decode then computes any candidate's neutral
mass as headgroup_mass + C*CH2 - DB*H2 + Ox*OXY, exactly.

NEGATIVE residual element counts are KEPT (v3): ring/backbone-unsaturated classes
(sterol skeletons -> H-6; Cer|EBDS -> H-1 N1 O2) have a constant *negative-H*
headgroup that is still chemically exact (a negative count is just a term in
sum(element_mass * count)). The earlier builder rejected these, dropping sterols
and EBDS ceramides entirely.

Some signatures are genuinely AMBIGUOUS at the SUM-token level: the headgroup
decoration (sterol sulfate, acylcarnitine, hydroxy/oxo on a FA) is not encoded in
the tokens, so several distinct headgroups share one signature. For those we emit
a CANDIDATE SET (the distinct residuals observed, by frequency) covering >=`cover`
of the records; A1's mass-constrained decode and reranking accept any candidate.

This replaces the data-fit OLS `CompositionMassModel` (off by ~3187 ppm median on
curated/MassSpecGym).

Usage:  python scripts/00c_build_exact_mass.py --config configs/exp-exact.yaml
Output: <class_mass_path sibling> data_processed/class_exact_mass.json
Optional supplement (merged if present): data_processed/headgroup_supplement.json
    {"signatures": {"ST||0|0": ["O3S"]}}  -- extra headgroup formulae per signature
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict, Counter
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


def atoms_mass(atoms: dict[str, int]) -> float:
    """Monoisotopic mass; counts may be negative (residual headgroups)."""
    return sum(_ISOTOPE_MASS[e] * n for e, n in atoms.items())


def atoms_str(atoms: dict[str, int]) -> str:
    """Hill-ordered display string; supports negative counts (e.g. 'H-6')."""
    order = (["C", "H"] if "C" in atoms else []) + sorted(
        e for e in atoms if e not in ("C", "H"))
    return "".join(f"{e}{atoms[e] if atoms[e] != 1 else ''}"
                   for e in order if atoms.get(e)) or "(none)"


def residual_head(c, atoms: dict[str, int]) -> dict[str, int]:
    """formula atoms - idealized chain atoms; negative counts kept."""
    chain = {"C": c.total_c,
             "H": 2 * c.total_c - 2 * (c.total_db or 0),
             "O": c.total_ox or 0}
    head = dict(atoms)
    for e, k in chain.items():
        head[e] = head.get(e, 0) - k
    return {e: n for e, n in head.items() if n != 0}


def res_key(head: dict[str, int]) -> tuple:
    """Hashable canonical key for a residual headgroup (order-free)."""
    return tuple(sorted(head.items()))


def sig_key(c) -> str:
    return f"{c.lipid_class}|{c.modifier or ''}|{c.n_ether}|{c.n_plasm}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp-exact.yaml")
    ap.add_argument("--trust", type=float, default=0.98,
                    help="dominant-residual fraction to mark a signature trusted-single")
    ap.add_argument("--cover", type=float, default=0.97,
                    help="cumulative fraction the candidate set must cover")
    ap.add_argument("--cand-floor", type=float, default=0.02,
                    help="drop candidate decorations rarer than this fraction (noise tail)")
    ap.add_argument("--max-cands", type=int, default=8,
                    help="cap the candidate set size (keeps the constraint tight)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    curated = Path(cfg["data"]["curated_dir"])
    out_path = Path(cfg["data"]["class_mass_path"]).parent / "class_exact_mass.json"
    supp_path = out_path.parent / "headgroup_supplement.json"

    # signature -> Counter(res_key) ; res_key -> dict(atoms) for display/mass
    sig_heads: dict[str, Counter] = defaultdict(Counter)
    key_atoms: dict[tuple, dict[str, int]] = {}
    sig_class: dict[str, str] = {}
    n_rec = n_bad_formula = 0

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
                head = residual_head(c, atoms)
                k = res_key(head)
                key_atoms.setdefault(k, head)
                kk = sig_key(c)
                sig_heads[kk][k] += 1
                sig_class[kk] = c.lipid_class

    # optional user supplement: extra candidate headgroups per signature
    supplement: dict[str, list[str]] = {}
    if supp_path.exists():
        supplement = (json.loads(supp_path.read_text(encoding="utf-8"))
                      .get("signatures", {}))

    # Resolve each signature.
    signatures = {}
    class_best: dict[str, tuple[int, dict]] = {}   # class -> (count, head atoms)
    n_trusted = n_ambiguous = 0
    for kk, heads in sig_heads.items():
        total = sum(heads.values())
        ranked = heads.most_common()
        best_key, best_n = ranked[0]
        purity = best_n / total
        trusted = purity >= args.trust

        # candidate set: top residuals (>= cand_floor, deduped by mass, top-K)
        # until cumulative coverage >= cover. Drops the long noise tail (e.g. FA's
        # 128 variants incl. mislabeled CoA/halogens) so the constraint stays tight.
        cands = []
        seen_mass = set()
        cum = 0.0
        for k, n in ranked:
            frac = n / total
            atoms = key_atoms[k]
            mass = atoms_mass(atoms)
            mkey = round(mass, 4)
            if mkey in seen_mass:        # dedup formulae that collide on mass
                continue
            if cands and frac < args.cand_floor:
                break                    # past the meaningful decorations
            seen_mass.add(mkey)
            cands.append({"formula": atoms_str(atoms), "mass": mass, "frac": frac})
            cum += frac
            if cum >= args.cover or len(cands) >= args.max_cands:
                break
        cover_got = cum
        # merge user-supplied extra decorations (frac 0.0 = not data-observed)
        seen = {c["formula"] for c in cands}
        for f in supplement.get(kk, []):
            a = parse_formula(f)
            if a is not None and atoms_str(a) not in seen:
                cands.append({"formula": atoms_str(a), "mass": atoms_mass(a), "frac": 0.0})

        best_atoms = key_atoms[best_key]
        signatures[kk] = {
            "headgroup_formula": atoms_str(best_atoms),
            "headgroup_mass": atoms_mass(best_atoms),
            "n": total, "purity": purity, "trusted": bool(trusted),
            "variants": len(heads), "cover": cover_got, "candidates": cands,
        }
        n_trusted += trusted
        n_ambiguous += not trusted
        cl = sig_class[kk]
        if trusted and best_n > class_best.get(cl, (0, None))[0]:
            class_best[cl] = (best_n, best_atoms)

    classes = {cl: {"headgroup_formula": atoms_str(a), "headgroup_mass": atoms_mass(a)}
               for cl, (n, a) in class_best.items()}

    out = {"signatures": signatures, "classes": classes,
           "trust": args.trust, "cover": args.cover}
    out_path.write_text(json.dumps(out, indent=0), encoding="utf-8")

    print(f"records scanned={n_rec} bad_formula={n_bad_formula}")
    print(f"signatures: total={len(signatures)} trusted={n_trusted} ambiguous={n_ambiguous}")
    print(f"class-level fallbacks: {len(classes)}")
    print(f"wrote {out_path}")
    # show the ambiguous ones (candidate sets the user may want to review)
    bad = sorted([(v["n"], k, v["purity"], v["variants"], v["candidates"])
                  for k, v in signatures.items() if not v["trusted"]], reverse=True)
    if bad:
        print("AMBIGUOUS signatures (n, sig, purity, cover, #variants -> candidate set):")
        for n, k, pur, var, cands in bad[:20]:
            cov = signatures[k]["cover"]
            cs = " ".join(f"{c['formula']}:{c['frac']:.0%}" for c in cands)
            print(f"  {n:6d}  {k:26s} pur={pur:.2f} cov={cov:.2f} var={var:3d}  {cs}")


if __name__ == "__main__":
    main()
