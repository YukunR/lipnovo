"""Memmap-backed dataset, on-the-fly augmentation, and padding collate."""

from __future__ import annotations

import json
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
        # InChIKey connectivity-block id (Phase B pairing); absent in old shards.
        ik_path = self.dir / "inchikey_id.npy"
        self.inchikey_id = np.load(ik_path, mmap_mode="r") if ik_path.exists() else None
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
    """Pad peaks and token sequences; build boolean padding masks (single-mode)."""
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


# --------------------------------------------------------------------------- #
# Phase B: paired (pos+neg) dataset and slotted collate
# --------------------------------------------------------------------------- #
_SLOT_KEYS = ("mz", "intensity", "precursor_mz", "adduct", "adduct_in",
              "polarity", "ce", "rt")


class PairedLipidDataset(Dataset):
    """Yields up to S=2 spectrum slots of one molecule, sharing one label.

    Units = paired molecules (sample one pos + one neg per access, fresh each epoch)
    + single-mode rows (pos-only / neg-only molecules). Rows of molecules reclaimed
    into the held-out fusion-eval set are excluded entirely.

    Labels follow the locked contract: a 2-slot example uses the molecule's
    MOST-RESOLVED annotation (``target_idx``); a 1-slot example (pos-only/neg-only,
    or a 2-slot example collapsed by ``pair_dropout``) uses that spectrum's OWN
    annotation — so single spectra are never taught to predict chains they don't show.
    """

    def __init__(self, shard_dir: str | Path, vocab: Vocab, augment: dict | None = None,
                 max_tokens: int = 40, seed: int = 0, pair_dropout: float = 0.0,
                 exclude_rows=None) -> None:
        self.base = LipidSpectraDataset(shard_dir, vocab, augment, max_tokens, seed)
        self.pair_dropout = float(pair_dropout)
        self._rng = np.random.default_rng(seed)
        d = Path(shard_dir)

        pz = np.load(d / "pairs.npz")
        self.target_idx = pz["target_idx"]
        self.pos_off, self.pos_idx = pz["pos_off"], pz["pos_idx"]
        self.neg_off, self.neg_idx = pz["neg_off"], pz["neg_idx"]
        self.M = len(self.target_idx)

        # Single units = ALL non-held-out rows (paired molecules' spectra appear BOTH
        # as single units — preserving full in-silico breadth, the key generalization
        # asset — AND inside paired units, which add fusion learning on top). Only the
        # reclaimed fusion-eval molecules are excluded from training.
        consumed = np.zeros(self.base.n, dtype=bool)
        heldout_file = d.parent / "heldout_blocks.json"
        if heldout_file.exists():
            blocks = set(json.loads(heldout_file.read_text()))
            legend = json.loads((d / "inchikeys.json").read_text())  # id-1 -> block
            ik = self.base.inchikey_id
            held_ids = {i + 1 for i, b in enumerate(legend) if b in blocks}
            if held_ids:
                consumed |= np.isin(ik, list(held_ids))
        # v5 leakage discipline: drop the train rows that are leaked twins of a
        # grouped DEV/TEST component (their species/InChIKey appears in DEV/TEST).
        excl = np.zeros(self.base.n, dtype=bool)
        if exclude_rows is not None and len(exclude_rows):
            er = np.asarray(list(exclude_rows), dtype=np.int64)
            er = er[(er >= 0) & (er < self.base.n)]
            excl[er] = True
            consumed |= excl
        self.single_rows = np.nonzero(~consumed)[0]
        # keep only paired molecules with NO excluded row (target/pos/neg)
        if excl.any():
            keep = []
            for m in range(self.M):
                rows = [int(self.target_idx[m])]
                rows += [int(x) for x in self.pos_idx[self.pos_off[m]:self.pos_off[m + 1]]]
                rows += [int(x) for x in self.neg_idx[self.neg_off[m]:self.neg_off[m + 1]]]
                if not any(excl[r] for r in rows if 0 <= r < self.base.n):
                    keep.append(m)
            self.pair_units = np.asarray(keep, dtype=np.int64)
        else:
            self.pair_units = np.arange(self.M, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.pair_units) + len(self.single_rows)

    def _label_from(self, item: dict) -> dict:
        return {k: item[k] for k in ("dec_in", "target", "roles", "neutral_mass",
                                     "class_id", "label_source", "index")}

    def _slot_from(self, item: dict) -> dict:
        return {k: item[k] for k in _SLOT_KEYS}

    def __getitem__(self, j: int) -> dict:
        nP = len(self.pair_units)
        if j >= nP:                                       # single-mode unit
            i = int(self.single_rows[j - nP])
            it = self.base[i]
            return {"slots": [self._slot_from(it)], **self._label_from(it)}
        # paired molecule: sample one pos + one neg
        m = int(self.pair_units[j])
        pi = self.pos_idx[self.pos_off[m]:self.pos_off[m + 1]]
        ni = self.neg_idx[self.neg_off[m]:self.neg_off[m + 1]]
        pos = int(pi[self._rng.integers(len(pi))])
        neg = int(ni[self._rng.integers(len(ni))])
        drop = self.pair_dropout > 0 and self._rng.random() < self.pair_dropout
        if drop:                                          # collapse to one slot -> OWN label
            keep = pos if self._rng.random() < 0.5 else neg
            it = self.base[keep]
            return {"slots": [self._slot_from(it)], **self._label_from(it)}
        pos_it, neg_it = self.base[pos], self.base[neg]   # 2 slots -> most-resolved label
        label_it = self.base[int(self.target_idx[m])]
        return {"slots": [self._slot_from(pos_it), self._slot_from(neg_it)],
                **self._label_from(label_it)}


def collate_pairs(batch: list[dict], pad_id: int, n_slots: int = 2) -> dict:
    """Pad to fixed S=n_slots slots. Per-slot peaks/conditioning + slot_present mask;
    shared (molecule-level) label tensors. Single-slot examples leave slot 1 absent."""
    B = len(batch)
    max_p = max((s["mz"].numel() for b in batch for s in b["slots"]), default=1)
    max_p = max(max_p, 1)
    max_t = max(int(b["target"].numel()) for b in batch)

    mz = torch.zeros(B, n_slots, max_p)
    inten = torch.zeros(B, n_slots, max_p)
    peak_mask = torch.ones(B, n_slots, max_p, dtype=torch.bool)         # True = pad
    slot_present = torch.zeros(B, n_slots, dtype=torch.bool)
    scal = {k: torch.zeros(B, n_slots, dtype=(torch.long if k in
            ("adduct", "adduct_in", "polarity") else torch.float32))
            for k in ("precursor_mz", "adduct", "adduct_in", "polarity", "ce", "rt")}

    dec_in = torch.full((B, max_t), pad_id, dtype=torch.long)
    target = torch.full((B, max_t), pad_id, dtype=torch.long)
    roles = torch.zeros(B, max_t, dtype=torch.long)

    for j, b in enumerate(batch):
        for s, slot in enumerate(b["slots"][:n_slots]):
            p = slot["mz"].numel()
            mz[j, s, :p] = slot["mz"]; inten[j, s, :p] = slot["intensity"]
            peak_mask[j, s, :p] = False; slot_present[j, s] = True
            for k in scal:
                scal[k][j, s] = slot[k]
        t = b["target"].numel()
        dec_in[j, :t] = b["dec_in"]; target[j, :t] = b["target"]; roles[j, :t] = b["roles"]

    stack = lambda k: torch.stack([b[k] for b in batch])  # noqa: E731
    out = {"mz": mz, "intensity": inten, "peak_mask": peak_mask,
           "slot_present": slot_present, "dec_in": dec_in, "target": target, "roles": roles,
           "neutral_mass": stack("neutral_mass"), "label_source": stack("label_source"),
           "class_id": stack("class_id"), "index": stack("index")}
    out.update(scal)
    return out

