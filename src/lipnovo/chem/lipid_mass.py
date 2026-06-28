"""Theoretical precursor m/z from a predicted lipid composition.

Two uses (see plan):

* training auxiliary head is supervised with the per-record neutral mass derived
  directly from ``formula`` (exact; :func:`neutral_mass_from_formula`);
* decode-time beam reranking needs a mass for a *generated* candidate that may be
  unseen, so we use a per-class linear model fit on the data
  (:class:`CompositionMassModel`).

The linear model predicts monoisotopic neutral mass from token-derived features
``[1, C, DB, Ox, n_ether, n_plasmalogen]`` via ordinary least squares per class
(with a global fallback for rare classes). With exact masses and tens of
thousands of rows per class OLS recovers physically meaningful coefficients
(C ≈ +14.0157, DB ≈ −2.0157, O ≈ +15.9949) and tiny residuals. No RDKit needed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

ELECTRON_MASS = 0.000548579909

# adduct -> (charge, multiplier_of_M, mass_shift_Da). Copied from
# LipidDatabase/utils/adduct_mass.py to stay RDKit-free.
ADDUCTS: dict[str, tuple[int, int, float]] = {
    "[M+H]+": (1, 1, 1.0072764),
    "[M+Na]+": (1, 1, 22.9892214),
    "[M+K]+": (1, 1, 38.9631581),
    "[M+NH4]+": (1, 1, 18.0338254),
    "[M+H-H2O]+": (1, 1, 1.0072764 - 18.0105646),
    "[M]+": (1, 1, 0.0),
    "[M+CH3OH+H]+": (1, 1, 33.0334914),
    "[2M+H]+": (1, 2, 1.0072764),
    "[2M+Na]+": (1, 2, 22.9892214),
    "[M-H]-": (-1, 1, -1.0072764),
    "[M+Cl]-": (-1, 1, 34.9694011),
    "[M+HCOO]-": (-1, 1, 44.9982),
    "[M+CHO2]-": (-1, 1, 44.9982),
    "[M+CH3COO]-": (-1, 1, 59.0138),
    "[M+C2H3O2]-": (-1, 1, 59.0138),
    "[M-H-H2O]-": (-1, 1, -1.0072764 - 18.0105646),
    "[M]-": (-1, 1, 0.0),
    "[2M-H]-": (-1, 2, -1.0072764),
}

_ISOTOPE_MASS = {
    "C": 12.0, "H": 1.0078250319, "N": 14.0030740052, "O": 15.9949146221,
    "P": 30.97376151, "S": 31.97207069, "Na": 22.98976928, "K": 38.96370649,
    "Cl": 34.96885268, "F": 18.99840322, "Br": 78.9183376, "D": 2.0141017779,
}
_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")

# Physical increments used as the OLS feature design / sanity reference.
CH2 = _ISOTOPE_MASS["C"] + 2 * _ISOTOPE_MASS["H"]      # +14.0157 per carbon
H2 = 2 * _ISOTOPE_MASS["H"]                            # -2.0157 per double bond
OXY = _ISOTOPE_MASS["O"]                               # +15.9949 per oxygen

_FEATURE_DIM = 6  # [1, C, DB, Ox, n_ether, n_plasm]


def neutral_mass_from_formula(formula: Optional[str]) -> Optional[float]:
    """Monoisotopic neutral mass from a Hill formula, or ``None`` if unparseable."""
    if not formula:
        return None
    total = 0.0
    matched = 0
    for m in _FORMULA_TOKEN.finditer(formula):
        element, count = m.group(1), m.group(2)
        if element not in _ISOTOPE_MASS:
            return None
        total += _ISOTOPE_MASS[element] * (int(count) if count else 1)
        matched += len(m.group(0))
    if matched != len(formula.strip()):
        return None
    return total


def precursor_mz_from_neutral(neutral_mass: float, adduct: str) -> Optional[float]:
    """Theoretical precursor m/z for a neutral mass and canonical adduct."""
    spec = ADDUCTS.get(adduct)
    if spec is None:
        return None
    charge, mult, shift = spec
    return (neutral_mass * mult + shift - charge * ELECTRON_MASS) / abs(charge)


def neutral_mass_from_precursor(precursor_mz: float, adduct: str) -> Optional[float]:
    """Invert :func:`precursor_mz_from_neutral`: the neutral mass implied by an
    observed precursor m/z under a canonical adduct (used by A1 to constrain SUM)."""
    spec = ADDUCTS.get(adduct)
    if spec is None:
        return None
    charge, mult, shift = spec
    return (precursor_mz * abs(charge) - shift + charge * ELECTRON_MASS) / mult


def ppm_error(observed: float, theoretical: float) -> float:
    return (observed - theoretical) / theoretical * 1.0e6


def adduct_polarity(adduct: str) -> Optional[str]:
    """Return ``"positive"`` / ``"negative"`` from the adduct's signed charge."""
    spec = ADDUCTS.get(adduct)
    if spec is None:
        return None
    return "positive" if spec[0] > 0 else "negative"


def candidate_adducts(polarity: Optional[str],
                      legend: Optional[list[str]] = None) -> list[str]:
    """Adducts consistent with a known polarity (intersected with ``legend``).

    ``polarity`` is ``"positive"``/``"negative"``; anything else (unknown) returns
    all adducts. When ``legend`` is given (the model's adduct vocabulary), only
    adducts present in it are returned, preserving its order.
    """
    pool = legend if legend is not None else list(ADDUCTS.keys())
    out = []
    for a in pool:
        if a not in ADDUCTS:
            continue
        if polarity in ("positive", "negative") and adduct_polarity(a) != polarity:
            continue
        out.append(a)
    return out


def composition_features(klass: str, total_c: int, total_db: int, total_ox: int,
                         n_ether: int, n_plasm: int) -> np.ndarray:
    return np.array([1.0, total_c, total_db, total_ox, n_ether, n_plasm], dtype=np.float64)


def fit_mass_model(rows: list[tuple[str, int, int, int, int, int, float]],
                   min_rows: int = 8) -> dict:
    """Fit OLS neutral-mass models keyed by structural signature.

    Within a fixed ``(class, modifier, n_chains)`` signature the backbone
    composition is constant, so neutral mass is an *exact* linear function of
    ``[1, C, DB, Ox, n_ether, n_plasm]`` and OLS recovers it to ~1e-4 Da. We
    fit at three granularities and fall back from the most specific available:
    ``sig`` -> ``class`` -> ``global``.

    Parameters
    ----------
    rows
        ``(sig_key, C, DB, Ox, n_ether, n_plasm, neutral_mass)`` tuples, where
        ``sig_key`` is a string ``"class|modifier|n_chains"`` whose first field
        (before ``|``) is the lipid class used for the coarse fallback.
    min_rows
        Minimum rows to fit a signature/class model (else fall back).
    """
    def _solve(X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        return coef

    by_sig: dict[str, list] = {}
    by_class: dict[str, list] = {}
    all_X, all_y = [], []
    for sig, c, db, ox, ne, npl, mass in rows:
        feat = composition_features("", c, db, ox, ne, npl)
        klass = sig.split("|", 1)[0]
        by_sig.setdefault(sig, [[], []])
        by_sig[sig][0].append(feat); by_sig[sig][1].append(mass)
        by_class.setdefault(klass, [[], []])
        by_class[klass][0].append(feat); by_class[klass][1].append(mass)
        all_X.append(feat); all_y.append(mass)

    global_coef = _solve(all_X, all_y)

    def _fit_group(group):
        out = {}
        for key, (X, y) in group.items():
            if len(y) >= min_rows:
                try:
                    out[key] = _solve(X, y).tolist()
                except np.linalg.LinAlgError:
                    pass
        return out

    return {
        "global": global_coef.tolist(),
        "classes": _fit_group(by_class),
        "signatures": _fit_group(by_sig),
    }


def signature_key(lipid_class: str, modifier: Optional[str], n_chains: int) -> str:
    return f"{lipid_class}|{modifier or ''}|{n_chains}"


@dataclass
class CompositionMassModel:
    """Predicts neutral mass / precursor m/z from a token-level composition.

    Two backends:
    * **exact** (preferred): a per-signature headgroup mass table built from the raw
      `formula` field (``class_exact_mass.json``). neutral mass =
      ``headgroup_mass + C*CH2 - DB*H2 + Ox*OXY`` — chemically exact for trusted
      signatures (acyl-chain classes). Untrusted/unknown signatures return ``None``
      so decode SKIPS the mass prior instead of applying a wrong one.
    * **OLS** (fallback when no exact table): the legacy data-fit linear model.
    """

    global_coef: np.ndarray
    class_coef: dict[str, np.ndarray]
    sig_coef: dict[str, np.ndarray]
    exact_sig: dict[str, float] | None = None   # "class|mod|ne|npl" -> headgroup mass (trusted only)
    cand_sig: dict[str, list[float]] | None = None  # sig -> candidate headgroup masses (ambiguous-aware)

    @classmethod
    def load(cls, path: str | Path, exact_path: str | Path | None = None) -> "CompositionMassModel":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        exact_sig = None
        cand_sig = None
        if exact_path is not None and Path(exact_path).exists():
            ex = json.loads(Path(exact_path).read_text(encoding="utf-8"))
            sigs = ex.get("signatures", {})
            exact_sig = {k: float(v["headgroup_mass"])
                         for k, v in sigs.items() if v.get("trusted")}
            # candidate headgroup masses for EVERY signature (trusted -> 1 entry).
            # Built by 00c v3; older tables without "candidates" fall back to the
            # single trusted mass so behaviour is unchanged.
            cand_sig = {}
            for k, v in sigs.items():
                cands = v.get("candidates")
                if cands:
                    cand_sig[k] = [float(c["mass"]) for c in cands]
                elif v.get("trusted"):
                    cand_sig[k] = [float(v["headgroup_mass"])]
        return cls(
            global_coef=np.asarray(d["global"], dtype=np.float64),
            class_coef={k: np.asarray(v, dtype=np.float64) for k, v in d["classes"].items()},
            sig_coef={k: np.asarray(v, dtype=np.float64)
                      for k, v in d.get("signatures", {}).items()},
            exact_sig=exact_sig,
            cand_sig=cand_sig,
        )

    def _coef(self, lipid_class: str, modifier: Optional[str], n_chains: int) -> np.ndarray:
        sig = signature_key(lipid_class, modifier, n_chains)
        if sig in self.sig_coef:
            return self.sig_coef[sig]
        if lipid_class in self.class_coef:
            return self.class_coef[lipid_class]
        return self.global_coef

    def neutral_mass(self, lipid_class: str, total_c: int, total_db: int, total_ox: int,
                     modifier: Optional[str] = None, n_chains: int = 0,
                     n_ether: int = 0, n_plasm: int = 0) -> Optional[float]:
        if self.exact_sig is not None:
            # exact backend: headgroup + chain increments; None when the signature is
            # not a trusted exact one (decode then skips the mass prior).
            sig = f"{lipid_class}|{modifier or ''}|{n_ether}|{n_plasm}"
            base = self.exact_sig.get(sig)
            if base is None:
                return None
            return float(base + total_c * CH2 - total_db * H2 + total_ox * OXY)
        coef = self._coef(lipid_class, modifier, n_chains)
        feat = composition_features(lipid_class, total_c, total_db, total_ox, n_ether, n_plasm)
        return float(feat @ coef)

    def precursor_mz(self, lipid_class: str, total_c: int, total_db: int, total_ox: int,
                     adduct: str, modifier: Optional[str] = None, n_chains: int = 0,
                     n_ether: int = 0, n_plasm: int = 0) -> Optional[float]:
        mass = self.neutral_mass(lipid_class, total_c, total_db, total_ox,
                                 modifier, n_chains, n_ether, n_plasm)
        if mass is None:
            return None
        return precursor_mz_from_neutral(mass, adduct)

    def headgroup_candidates(self, lipid_class: str, modifier: Optional[str],
                             n_ether: int, n_plasm: int) -> list[float]:
        """Candidate headgroup masses for a signature (A1/A2).

        Returns several masses for ambiguous signatures (decoration not in tokens),
        one for a trusted signature, and ``[]`` for an unknown/OLS-only signature
        (decode then applies no mass prior/constraint). Mirrors the exact backend:
        when no exact table is loaded this is empty (OLS has no hard candidates).
        """
        sig = f"{lipid_class}|{modifier or ''}|{n_ether}|{n_plasm}"
        if self.cand_sig is not None and sig in self.cand_sig:
            return self.cand_sig[sig]
        if self.exact_sig is not None:
            base = self.exact_sig.get(sig)
            return [base] if base is not None else []
        return []

    def neutral_mass_candidates(self, lipid_class: str, total_c: int, total_db: int,
                                total_ox: int, modifier: Optional[str] = None,
                                n_chains: int = 0, n_ether: int = 0,
                                n_plasm: int = 0) -> list[float]:
        """Candidate neutral masses for a composition = each candidate headgroup
        plus the (exact) chain increment ``C*CH2 - DB*H2 + Ox*OXY``."""
        bases = self.headgroup_candidates(lipid_class, modifier, n_ether, n_plasm)
        if not bases:
            return []
        inc = total_c * CH2 - total_db * H2 + total_ox * OXY
        return [b + inc for b in bases]

    def precursor_mz_candidates(self, lipid_class: str, total_c: int, total_db: int,
                                total_ox: int, adduct: str, modifier: Optional[str] = None,
                                n_chains: int = 0, n_ether: int = 0,
                                n_plasm: int = 0) -> list[float]:
        """Candidate precursor m/z values under ``adduct`` (one per candidate headgroup)."""
        out = []
        for m in self.neutral_mass_candidates(lipid_class, total_c, total_db, total_ox,
                                              modifier, n_chains, n_ether, n_plasm):
            mz = precursor_mz_from_neutral(m, adduct)
            if mz is not None:
                out.append(mz)
        return out

