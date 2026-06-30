"""Fragment-ion consistency for chain-level structure (A4).

The precursor mass constrains only the *totals* (`<SUM>`); it is blind to the chain
split (`molecular_key`) — two acyl arrangements of the same totals sit on the SAME
mass shell. The information that distinguishes them lives in the MS2 FRAGMENT peaks:
fatty-acyl carboxylate ions and acyl/ketene neutral losses. This module scores how
well a predicted composition's chains are *witnessed* by the observed peaks, and —
crucially — does so CONTRASTIVELY against the mass-degenerate alternatives (decoys),
which is what actually attacks chain-split and C<->DB rather than the precursor mass.

Design notes:
* class/adduct/polarity-AWARE: which fragment types are diagnostic depends on the
  lipid (a chains-only scorer would penalize samples with no chain-fragment
  mechanism). `eligible_fragment_types` returns the allowed set, possibly empty.
* APPLICABILITY GATE: when no fragment type is eligible (or the comp has no chains),
  `frag_score` returns ``None`` — the caller must treat that as "no signal" (neither
  reward nor penalty), NOT zero.
* all theoretical m/z reuse the canonical masses in :mod:`lipid_mass` (RDKit-free).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from .lipid_mass import (CH2, H2, OXY, ADDUCTS, adduct_polarity,
                         precursor_mz_from_neutral)
from ..data.targets import Composition, ChainComp

WATER = 2 * 1.0078250319 + 15.9949146221            # 18.0106, ketene = FA - H2O

# Lipid categories whose acyl chains produce diagnostic FA fragments / neutral
# losses. Glycerophospholipids (GP) and glycerolipids (GL) are the canonical case;
# refine empirically with scripts/11_frag_probe.py before tightening A4.1/A4.2.
ACYL_CATEGORIES = {"GP", "GL"}

FRAG_TYPES = ("fa_carboxylate", "fa_loss", "ketene_loss")


def fa_neutral_mass(carbons: int, db: int, ox: int) -> float:
    """Monoisotopic neutral mass of a free fatty acid C(carbons):(db):(ox).

    A saturated FA C_nH_2nO_2 == n*CH2 + 2*OXY; each double bond removes H2, each
    extra oxygen adds OXY. (palmitic C16:0 -> 256.2402, validated.)
    """
    return carbons * CH2 - db * H2 + (2 + ox) * OXY


def eligible_fragment_types(category, lipid_class, polarity, adduct) -> set[str]:
    """Fragment types diagnostic for this lipid/ionization (the applicability gate).

    Empty set => fragment scoring is not applicable to this sample.
    """
    if category not in ACYL_CATEGORIES:
        return set()
    if polarity == "negative":
        # FA carboxylate [FA-H]- is the gold-standard chain readout in neg mode;
        # acyl/ketene neutral losses give the complementary lyso ions.
        return {"fa_carboxylate", "fa_loss", "ketene_loss"}
    if polarity == "positive":
        # carboxylate anions don't form in + mode; chains show via neutral loss.
        return {"fa_loss", "ketene_loss"}
    return set()


def expected_chain_fragments(chain: ChainComp, types: set[str],
                             precursor_mz: float | None, charge: int) -> list[float]:
    """Theoretical m/z of the eligible chain-diagnostic fragments for one chain."""
    fa = fa_neutral_mass(chain.carbons, chain.db, chain.oxygens)
    z = abs(charge) or 1
    out: list[float] = []
    if "fa_carboxylate" in types:
        mz = precursor_mz_from_neutral(fa, "[M-H]-")     # [FA-H]-
        if mz is not None:
            out.append(mz)
    if precursor_mz is not None and np.isfinite(precursor_mz):
        if "fa_loss" in types:                            # neutral loss of the acid
            out.append(precursor_mz - fa / z)
        if "ketene_loss" in types:                        # neutral loss of the ketene
            out.append(precursor_mz - (fa - WATER) / z)
    return [m for m in out if m > 0]


def _chain_evidence(chain, types, peaks_mz, peaks_int, precursor_mz, charge,
                    tol_ppm: float) -> float:
    """Strongest observed-peak intensity matching ANY eligible fragment of ``chain``.

    Peaks are base-peak-normalized (~[0,1]); 0.0 means no eligible fragment found.
    """
    frags = expected_chain_fragments(chain, types, precursor_mz, charge)
    best = 0.0
    for f in frags:
        m = np.abs(peaks_mz - f) / f * 1e6 <= tol_ppm
        if m.any():
            best = max(best, float(peaks_int[m].max()))
    return best


def frag_score(comp: Composition, peaks_mz, peaks_int, precursor_mz, adduct,
               tol_ppm: float = 20.0, top_k: int | None = None) -> float | None:
    """Mean top chain-evidence over the predicted chains, or ``None`` if not applicable.

    ``None`` = applicability gate (no eligible fragment mechanism / no chains) — the
    caller must skip the sample, not score it 0.
    """
    if comp is None or not comp.ok or not comp.chains or not comp.lipid_class:
        return None
    pol = adduct_polarity(adduct) if adduct else None
    types = eligible_fragment_types(comp.category, comp.lipid_class, pol, adduct)
    if not types:
        return None
    charge = ADDUCTS.get(adduct, (1, 1, 0.0))[0]
    peaks_mz = np.asarray(peaks_mz, dtype=np.float64)
    peaks_int = np.asarray(peaks_int, dtype=np.float64)
    evs = sorted((_chain_evidence(c, types, peaks_mz, peaks_int, precursor_mz,
                                  charge, tol_ppm) for c in comp.chains), reverse=True)
    k = top_k or len(evs)
    return float(np.mean(evs[:k])) if evs else None


def chain_split_decoys(comp: Composition, max_decoys: int = 12) -> list[Composition]:
    """Alternative chain splits with the SAME species totals (==same mass shell).

    Moves carbons/double-bonds between pairs of chains so total_c/total_db/total_ox
    are conserved (species_key + precursor mass unchanged) but molecular_key differs.
    These are the pure chain-split competitors the fragment evidence must beat.
    """
    chains = comp.chains
    n = len(chains)
    if n < 2:
        return []
    seen = {comp.molecular_key()}
    decoys: list[Composition] = []
    moves = [(2, 0), (-2, 0), (0, 1), (0, -1), (2, 1), (-2, -1), (2, -1), (-2, 1)]
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            for dc, ddb in moves:
                new = [ChainComp(c.carbons, c.db, c.oxygens, c.prefix) for c in chains]
                new[i].carbons += dc; new[i].db += ddb
                new[j].carbons -= dc; new[j].db -= ddb
                if any(x.carbons < 2 or x.db < 0 or x.db > x.carbons // 2
                       or x.oxygens < 0 for x in new):
                    continue
                d = copy.copy(comp)
                d.chains = new
                key = d.molecular_key()
                if key in seen:
                    continue
                seen.add(key)
                decoys.append(d)
                if len(decoys) >= max_decoys:
                    return decoys
    return decoys


def frag_margin(comp: Composition, peaks_mz, peaks_int, precursor_mz, adduct,
                tol_ppm: float = 20.0, top_k: int | None = None,
                max_decoys: int = 12) -> float | None:
    """``frag_score(comp) - max frag_score(chain-split decoys)``, or ``None``.

    Positive => the spectrum's chain-specific ions support this split over its
    mass-degenerate competitors. ``None`` when not applicable or no decoys exist
    (e.g. a single-chain lipid — chain split is not a degree of freedom).
    """
    s = frag_score(comp, peaks_mz, peaks_int, precursor_mz, adduct, tol_ppm, top_k)
    if s is None:
        return None
    decoys = chain_split_decoys(comp, max_decoys=max_decoys)
    if not decoys:
        return None
    best_decoy = 0.0
    for d in decoys:
        ds = frag_score(d, peaks_mz, peaks_int, precursor_mz, adduct, tol_ppm, top_k)
        if ds is not None:
            best_decoy = max(best_decoy, ds)
    return s - best_decoy
