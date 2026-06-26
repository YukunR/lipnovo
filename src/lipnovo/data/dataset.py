"""Memmap-backed dataset, on-the-fly augmentation, and padding collate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .vocab import Vocab
from .targets import role_codes

# label_source legend is fixed in preprocess.py:
#   ["unknown", "library", "in_silico", "curated", "standard"]
# Only in_silico spectra are idealized (exact m/z, complete peaks, clean
# intensities) and get the heavier `augment.insilico` corruption.
IN_SILICO_SOURCE_ID = 2


class LipidSpectraDataset(Dataset):
    """Reads preprocessed NumPy shards for one split.

    Returns per item a dict of tensors; peaks are augmented in-place when
    ``augment`` config is provided (train only).
    """

    def __init__(self, shard_dir: str | Path, vocab: Vocab,
                 augment: dict | None = None, max_tokens: int = 40,
                 seed: int = 0) -> None:
        self.dir = Path(shard_dir)
        self.vocab = vocab
        self.augment = augment if (augment and augment.get("enabled")) else None
        self.max_tokens = max_tokens
        mm = lambda n: np.load(self.dir / n, mmap_mode="r")  # noqa: E731
        self.mz = mm("mz.npy")
        self.intensity = mm("intensity.npy")
        self.peak_off = np.load(self.dir / "peak_off.npy")
        self.tokens = mm("tokens.npy")
        self.tok_off = np.load(self.dir / "tok_off.npy")
        self.precursor = mm("precursor_mz.npy")
        self.adduct = mm("adduct.npy")
        self.polarity = mm("polarity.npy")
        self.ce = mm("ce.npy")
        self.rt = mm("rt.npy")
        self.neutral_mass = mm("neutral_mass.npy")
        self.label_source = mm("label_source.npy")
        self.class_id = mm("class_id.npy")
        self.source = mm("source.npy")
        self.n = len(self.peak_off) - 1
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.n

    def _eff_aug(self, label_source: int) -> dict:
        """Resolve the augmentation knobs for one sample: base knobs, with the
        ``insilico`` override block merged in for in-silico (idealized) spectra."""
        a = self.augment
        ov = a.get("insilico")
        if ov and label_source == IN_SILICO_SOURCE_ID:
            return {**a, **ov}
        return a

    def _augment(self, mz: np.ndarray, it: np.ndarray, label_source: int):
        a = self._eff_aug(label_source)
        rng = self._rng
        # drop peaks (keep at least min_keep)
        if mz.size > a["min_keep_peaks"]:
            p_drop = a["peak_dropout"] + a["remove_low_intensity_p"] * (it < 0.05)
            keep = rng.random(mz.size) >= p_drop
            if keep.sum() < a["min_keep_peaks"]:
                keep = np.zeros(mz.size, bool)
                keep[np.argsort(it)[-a["min_keep_peaks"]:]] = True
            mz, it = mz[keep], it[keep]
        # m/z jitter (ppm) and intensity jitter
        if a["mz_jitter_ppm"] > 0:
            mz = mz * (1.0 + rng.normal(0, a["mz_jitter_ppm"] * 1e-6, mz.size)).astype(np.float32)
        if a["intensity_jitter"] > 0:
            it = it * (1.0 + rng.normal(0, a["intensity_jitter"], it.size)).astype(np.float32)
            it = np.clip(it, 1e-4, None)
        # multiplicative log-normal intensity warp: unlike the order-preserving
        # jitter above, this breaks the idealized in-silico intensity *ranking*
        # (experimental intensities are far noisier). Renormalize base peak to ~1.
        lw = a.get("intensity_logwarp", 0.0)
        if lw > 0 and it.size > 0:
            it = it * np.exp(rng.normal(0, lw, it.size)).astype(np.float32)
            m = float(it.max())
            if m > 0:
                it = it / m
            it = np.clip(it, 1e-4, None)
        # add random noise peaks within observed m/z range
        nmax = a["noise_peaks_max"]
        if nmax > 0 and mz.size > 0:
            k = int(rng.integers(0, nmax + 1))
            if k:
                lo, hi = float(mz.min()), float(mz.max() + 1.0)
                nmz = rng.uniform(lo, hi, k).astype(np.float32)
                nit = (rng.random(k) * a["noise_peak_intensity"]).astype(np.float32)
                mz = np.concatenate([mz, nmz]); it = np.concatenate([it, nit])
                order = np.argsort(mz); mz, it = mz[order], it[order]
        return mz, it

    def __getitem__(self, i: int) -> dict:
        p0, p1 = int(self.peak_off[i]), int(self.peak_off[i + 1])
        t0, t1 = int(self.tok_off[i]), int(self.tok_off[i + 1])
        mz = np.array(self.mz[p0:p1], dtype=np.float32)
        it = np.array(self.intensity[p0:p1], dtype=np.float32)
        if self.augment is not None:
            mz, it = self._augment(mz, it, int(self.label_source[i]))
        ids = np.array(self.tokens[t0:t1], dtype=np.int64)[: self.max_tokens]

        bos = self.vocab.bos_id
        dec_in = np.concatenate([[bos], ids[:-1]]).astype(np.int64)  # [BOS, t0..t_{n-1}]
        target = ids                                                 # [t0..t_{n-1}, EOS]
        roles = np.asarray(role_codes(self.vocab.decode(ids.tolist())), dtype=np.int64)

        prec = float(self.precursor[i]); prec = prec if np.isfinite(prec) else float("nan")
        ce = float(self.ce[i]); rt = float(self.rt[i]); nm = float(self.neutral_mass[i])
        return {
            "mz": torch.from_numpy(mz),
            "intensity": torch.from_numpy(it),
            "dec_in": torch.from_numpy(dec_in),
            "target": torch.from_numpy(target),
            "roles": torch.from_numpy(roles),
            "precursor_mz": torch.tensor(prec, dtype=torch.float32),
            "adduct": torch.tensor(int(self.adduct[i]), dtype=torch.long),
            "adduct_in": torch.tensor(int(self.adduct[i]), dtype=torch.long),
            "polarity": torch.tensor(int(self.polarity[i]), dtype=torch.long),
            "ce": torch.tensor(ce, dtype=torch.float32),
            "rt": torch.tensor(rt, dtype=torch.float32),
            "neutral_mass": torch.tensor(nm, dtype=torch.float32),
            "label_source": torch.tensor(int(self.label_source[i]), dtype=torch.long),
            "class_id": torch.tensor(int(self.class_id[i]), dtype=torch.long),
            "source": torch.tensor(int(self.source[i]), dtype=torch.long),
            "index": torch.tensor(i, dtype=torch.long),
        }


def collate(batch: list[dict], pad_id: int) -> dict:
    """Pad peaks and token sequences; build boolean padding masks."""
    B = len(batch)
    max_p = max(int(b["mz"].numel()) for b in batch)
    max_t = max(int(b["target"].numel()) for b in batch)
    max_p = max(max_p, 1)

    mz = torch.zeros(B, max_p, dtype=torch.float32)
    inten = torch.zeros(B, max_p, dtype=torch.float32)
    peak_mask = torch.ones(B, max_p, dtype=torch.bool)            # True = pad
    dec_in = torch.full((B, max_t), pad_id, dtype=torch.long)
    target = torch.full((B, max_t), pad_id, dtype=torch.long)
    roles = torch.zeros(B, max_t, dtype=torch.long)

    for j, b in enumerate(batch):
        p = b["mz"].numel()
        mz[j, :p] = b["mz"]; inten[j, :p] = b["intensity"]; peak_mask[j, :p] = False
        t = b["target"].numel()
        dec_in[j, :t] = b["dec_in"]; target[j, :t] = b["target"]; roles[j, :t] = b["roles"]

    stack = lambda k: torch.stack([b[k] for b in batch])  # noqa: E731
    return {
        "mz": mz, "intensity": inten, "peak_mask": peak_mask,
        "dec_in": dec_in, "target": target, "roles": roles,
        "precursor_mz": stack("precursor_mz"), "adduct": stack("adduct"),
        "adduct_in": stack("adduct_in"),
        "polarity": stack("polarity"), "ce": stack("ce"), "rt": stack("rt"),
        "neutral_mass": stack("neutral_mass"), "label_source": stack("label_source"),
        "class_id": stack("class_id"), "source": stack("source"), "index": stack("index"),
    }
