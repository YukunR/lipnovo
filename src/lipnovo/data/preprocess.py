"""Convert curated JSONL into compact NumPy shards for fast training.

Layout per split (under ``processed_dir/<split>/``), all memmap-friendly ``.npy``:

ragged peaks
    ``mz.npy`` float32 [P], ``intensity.npy`` float32 [P] (base-peak=1),
    ``peak_off.npy`` int64 [N+1]
ragged targets (raw target_tokens encoded to ids; ``<EOS>`` included, no ``<BOS>``)
    ``tokens.npy`` int16 [T], ``tok_off.npy`` int64 [N+1]
per-record conditioning
    ``precursor_mz.npy`` f32, ``adduct.npy`` int16, ``polarity.npy`` int8,
    ``ce.npy`` f32 (nan=missing), ``rt.npy`` f32 (nan=missing),
    ``neutral_mass.npy`` f32 (nan=missing; mass-head target)
per-record eval metadata
    ``label_source.npy`` int8, ``class_id.npy`` int16, ``source.npy`` int8
``meta.json``
    counts and the adduct/polarity/label_source/source/class legends.

Intensities use ``normalized_intensity`` (base peak=100) when present, else are
derived from ``intensity``; both are divided by 100 so the base peak is ~1.0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import iter_jsonl                                    # noqa: E402
from lipnovo.data.vocab import Vocab                                    # noqa: E402
from lipnovo.data.targets import parse_tokens                          # noqa: E402
from lipnovo.chem.lipid_mass import neutral_mass_from_formula          # noqa: E402

# Fixed conditioning legends (id 0 reserved for unknown/missing).
ADDUCTS = ["<unk>", "[M-H]-", "[M+CH3COO]-", "[M+HCOO]-", "[M+NH4]+",
           "[M+H]+", "[M+Na]+", "[M+K]+", "[M+Cl]-", "[M]+", "[M]-",
           "[M+H-H2O]+", "[M-H-H2O]-", "[2M+H]+", "[2M-H]-"]
POLARITY = ["unknown", "positive", "negative"]
LABEL_SOURCE = ["unknown", "library", "in_silico", "curated", "standard"]


def recover_polarity(rec: dict) -> str:
    """Polarity from the field, else inferred from the adduct sign (many curated
    records have polarity=null but a polarity-determinate adduct, e.g. [M+H]+)."""
    p = rec.get("polarity")
    if p in ("positive", "negative"):
        return p
    for fld in ("adduct", "raw_adduct"):
        a = rec.get(fld)
        if isinstance(a, str):
            a = a.strip()
            if a.endswith("+"):
                return "positive"
            if a.endswith("-"):
                return "negative"
    return "unknown"


def _select_peaks(mz: list[float], inten: list[float], max_peaks: int):
    """Top-k peaks by intensity, re-sorted by m/z; intensities scaled /100."""
    n = min(len(mz), len(inten))
    mz = np.asarray(mz[:n], dtype=np.float64)
    it = np.asarray(inten[:n], dtype=np.float64)
    keep = (mz > 0) & np.isfinite(mz) & np.isfinite(it) & (it > 0)
    mz, it = mz[keep], it[keep]
    if mz.size == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    if mz.size > max_peaks:
        idx = np.argpartition(it, -max_peaks)[-max_peaks:]
        mz, it = mz[idx], it[idx]
    order = np.argsort(mz)
    mz, it = mz[order], it[order]
    it = it / 100.0  # normalized_intensity base peak is 100
    return mz.astype(np.float32), it.astype(np.float32)


def build_split(path: Path, out_dir: Path, vocab: Vocab, max_peaks: int,
                limit: int | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    adduct_idx = {a: i for i, a in enumerate(ADDUCTS)}
    pol_idx = {p: i for i, p in enumerate(POLARITY)}
    ls_idx = {s: i for i, s in enumerate(LABEL_SOURCE)}
    class_legend: list[str] = []
    class_idx: dict[str, int] = {}
    source_legend: list[str] = []
    source_idx: dict[str, int] = {}
    ik_legend: list[str] = []          # InChIKey connectivity blocks (first 14 chars)
    ik_idx: dict[str, int] = {}

    mz_all, it_all, peak_off = [], [], [0]
    tok_all, tok_off = [], [0]
    precursor, adduct, polarity, ce, rt, nmass = [], [], [], [], [], []
    label_source, class_id, source_id, inchikey_id = [], [], [], []
    n = n_skip = 0

    for rec in iter_jsonl(path, limit=limit):
        lab = rec.get("label") or {}
        tt = lab.get("target_tokens") or []
        if not tt:
            n_skip += 1
            continue
        mz, it = _select_peaks(rec.get("mz") or [],
                               rec.get("normalized_intensity") or rec.get("intensity") or [],
                               max_peaks)
        if mz.size == 0:
            n_skip += 1
            continue

        ids = vocab.encode(tt)
        mz_all.append(mz); it_all.append(it); peak_off.append(peak_off[-1] + mz.size)
        tok_all.append(np.asarray(ids, dtype=np.int16)); tok_off.append(tok_off[-1] + len(ids))

        precursor.append(rec.get("precursor_mz") if rec.get("precursor_mz") is not None else np.nan)
        adduct.append(adduct_idx.get(rec.get("adduct"), 0))
        polarity.append(pol_idx.get(recover_polarity(rec), 0))
        col = rec.get("collision") or {}
        ce.append(col.get("energy") if col.get("energy") is not None else np.nan)
        rt.append(rec.get("rt_normalized") if rec.get("rt_normalized") is not None else np.nan)
        nmass.append(neutral_mass_from_formula(rec.get("formula")) or np.nan)

        label_source.append(ls_idx.get(rec.get("label_source") or "unknown", 0))
        cls = lab.get("main_class") or lab.get("lipid_class") or "?"
        if cls not in class_idx:
            class_idx[cls] = len(class_legend); class_legend.append(cls)
        class_id.append(class_idx[cls])
        src = rec.get("source") or "?"
        if src not in source_idx:
            source_idx[src] = len(source_legend); source_legend.append(src)
        source_id.append(source_idx[src])
        # InChIKey connectivity block (first 14 chars) = molecule identity for pairing;
        # id 0 reserved for missing.
        ik = rec.get("inchikey")
        ikb = ik[:14] if isinstance(ik, str) and len(ik) >= 14 else None
        if ikb is None:
            inchikey_id.append(0)
        else:
            if ikb not in ik_idx:
                ik_idx[ikb] = len(ik_legend) + 1; ik_legend.append(ikb)  # +1: 0=missing
            inchikey_id.append(ik_idx[ikb])
        n += 1

    def _save(name, arr, dtype):
        np.save(out_dir / name, np.asarray(arr, dtype=dtype))

    np.save(out_dir / "mz.npy", np.concatenate(mz_all) if mz_all else np.zeros(0, np.float32))
    np.save(out_dir / "intensity.npy", np.concatenate(it_all) if it_all else np.zeros(0, np.float32))
    _save("peak_off.npy", peak_off, np.int64)
    np.save(out_dir / "tokens.npy", np.concatenate(tok_all) if tok_all else np.zeros(0, np.int16))
    _save("tok_off.npy", tok_off, np.int64)
    _save("precursor_mz.npy", precursor, np.float32)
    _save("adduct.npy", adduct, np.int16)
    _save("polarity.npy", polarity, np.int8)
    _save("ce.npy", ce, np.float32)
    _save("rt.npy", rt, np.float32)
    _save("neutral_mass.npy", nmass, np.float32)
    _save("label_source.npy", label_source, np.int8)
    _save("class_id.npy", class_id, np.int16)
    _save("source.npy", source_id, np.int8)
    _save("inchikey_id.npy", inchikey_id, np.int32)

    meta = {
        "n": n, "n_skip": n_skip, "max_peaks": max_peaks,
        "adducts": ADDUCTS, "polarity": POLARITY, "label_source": LABEL_SOURCE,
        "classes": class_legend, "sources": source_legend,
        "n_inchikeys": len(ik_legend),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    # InChIKey block legend (index i -> inchikey_id i+1; id 0 = missing). Separate
    # file (can be ~500k lines for train) so meta.json stays small.
    (out_dir / "inchikeys.json").write_text(json.dumps(ik_legend), encoding="utf-8")
    return meta


def main() -> None:
    from lipnovo.utils import load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    curated = Path(cfg["data"]["curated_dir"])
    proc = Path(cfg["data"]["processed_dir"])
    max_peaks = cfg["data"]["max_peaks"]

    for split in args.splits:
        print(f"Preprocessing {split} ...")
        meta = build_split(curated / f"{split}.jsonl", proc / split, vocab, max_peaks, args.limit)
        print(f"  {split}: {meta['n']} records ({meta['n_skip']} skipped), "
              f"{len(meta['classes'])} classes")


if __name__ == "__main__":
    main()
