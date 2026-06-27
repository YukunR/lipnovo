"""Build pos/neg pairing indices from the preprocessed shards (Phase B).

Outputs (under processed_dir):
  <split>/pairs.npz   per paired molecule: target_idx + ragged pos_idx / neg_idx
                      (offsets), used by PairedLipidDataset for fused training.
  heldout_blocks.json train InChIKey blocks reclaimed into the fusion eval set —
                      EXCLUDED from training (held-out integrity).
  fusion_eval.json    {split: [{pos_idx, neg_idx, target_idx}, ...]} = the ~360
                      purely-experimental dual-mode molecules (train's 204 + val 79
                      + test 77) for measuring fused-vs-single at eval.

A molecule = one InChIKey connectivity block (inchikey_id in the shards). Splits do
not share blocks (molecule-level split), so train blocks can be safely held out.

Usage:  python scripts/05_build_pairs.py --config configs/phaseB.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lipnovo.utils import load_config                                   # noqa: E402
from lipnovo.data.vocab import Vocab                                    # noqa: E402
from lipnovo.data.targets import parse_tokens                          # noqa: E402

POS, NEG, IN_SILICO = 1, 2, 2   # polarity ids (pos=1,neg=2); label_source in_silico=2


def load_split(d: Path):
    return {
        "ik": np.load(d / "inchikey_id.npy"),
        "pol": np.load(d / "polarity.npy"),
        "ls": np.load(d / "label_source.npy"),
        "tokens": np.load(d / "tokens.npy"),
        "tok_off": np.load(d / "tok_off.npy"),
    }


def n_chains_of(s, i, vocab):
    t0, t1 = int(s["tok_off"][i]), int(s["tok_off"][i + 1])
    toks = vocab.decode([int(x) for x in s["tokens"][t0:t1]])
    c = parse_tokens(toks)
    return len(c.chains), (t1 - t0)


def molecules(s):
    """inchikey_id -> {'pos':[idx], 'neg':[idx]} for ids>0 with both modes."""
    by = defaultdict(lambda: {"pos": [], "neg": []})
    ik, pol = s["ik"], s["pol"]
    for i in range(len(ik)):
        k = int(ik[i])
        if k == 0:
            continue
        p = int(pol[i])
        if p == POS:
            by[k]["pos"].append(i)
        elif p == NEG:
            by[k]["neg"].append(i)
    return {k: v for k, v in by.items() if v["pos"] and v["neg"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phaseB.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    proc = Path(cfg["data"]["processed_dir"])
    vocab = Vocab.load(cfg["data"]["vocab_path"])

    fusion_eval: dict[str, list] = {}
    heldout_blocks: list[str] = []

    for split in ("train", "val", "test"):
        d = proc / split
        if not (d / "inchikey_id.npy").exists():
            continue
        s = load_split(d)
        legend = json.loads((d / "inchikeys.json").read_text())  # id-1 -> block
        both = molecules(s)

        targ, pos_off, neg_off, pos_idx, neg_idx = [], [0], [0], [], []
        elig = []   # (block, pos_idx[], neg_idx[], target_idx) purely-experimental
        train_pairs_keep = []  # molecule keys kept for training (exclude held-out)

        for k, v in both.items():
            rows = v["pos"] + v["neg"]
            tgt = max(rows, key=lambda i: n_chains_of(s, i, vocab))  # most-resolved
            purely_exp = all(int(s["ls"][i]) != IN_SILICO for i in rows)
            block = legend[k - 1]
            if purely_exp:
                elig.append({"block": block, "pos_idx": v["pos"], "neg_idx": v["neg"],
                             "target_idx": int(tgt)})
                if split == "train":
                    heldout_blocks.append(block)   # reclaim into eval; drop from training
                continue
            train_pairs_keep.append((k, v, tgt))

        # training pairs file (paired molecules NOT held out) — only meaningful for train
        for k, v, tgt in train_pairs_keep:
            targ.append(int(tgt))
            pos_idx.extend(v["pos"]); pos_off.append(len(pos_idx))
            neg_idx.extend(v["neg"]); neg_off.append(len(neg_idx))
        np.savez(d / "pairs.npz",
                 target_idx=np.asarray(targ, np.int64),
                 pos_off=np.asarray(pos_off, np.int64), pos_idx=np.asarray(pos_idx, np.int64),
                 neg_off=np.asarray(neg_off, np.int64), neg_idx=np.asarray(neg_idx, np.int64))
        if elig:
            fusion_eval[split] = elig
        print(f"{split}: paired molecules={len(both)} | training pairs kept={len(targ)} | "
              f"fusion-eval (purely-exp) molecules={len(elig)}")

    (proc / "heldout_blocks.json").write_text(json.dumps(sorted(set(heldout_blocks))))
    (proc / "fusion_eval.json").write_text(json.dumps(fusion_eval))
    n_eval = sum(len(v) for v in fusion_eval.values())
    print(f"\nheld-out train blocks (excluded from training): {len(set(heldout_blocks))}")
    print(f"fusion eval molecules total: {n_eval}  (splits: "
          f"{ {k: len(v) for k, v in fusion_eval.items()} })")


if __name__ == "__main__":
    main()
