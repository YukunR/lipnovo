"""Evaluate a checkpoint with grammar-constrained beam search.

Computes species / molecular-species / class / sequence accuracy on a split,
broken out by label source (library vs in_silico vs curated), and optionally
dumps per-prediction records (features + correctness) for confidence training.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from .data.vocab import Vocab
from .data.dataset import LipidSpectraDataset, collate
from .data.targets import parse_tokens
from .model.lipnovo_model import build_model
from .model.grammar import GrammarMasks, load_class_chaincount
from .chem.lipid_mass import CompositionMassModel
from .decode import decode_batch
from .metrics import MetricAccumulator
from .leakage import load_seen_sets, load_novel_manifest


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    return ckpt


def run_decode_eval(model, loader, vocab, masks, mass_model, adduct_legend,
                    ls_legend, cfg, device, enforce_sum=True, dump=None,
                    progress=False, polarity_legend=None, adduct_known=False,
                    seen_sets=None):
    """Decode every batch in ``loader`` and accumulate accuracy metrics.

    Shared by full evaluation ([`evaluate`]) and the in-training real-decode
    validation (``train.decode_val``). When ``dump`` is a list, per-prediction
    feature records (for confidence training) are appended to it.

    ``adduct_known=False`` (default) hides the adduct from the encoder and infers
    it (the realistic de-novo setting); ``True`` feeds the true adduct (oracle).

    ``seen_sets`` = ``(species_repr_set, molecular_repr_set)`` from
    [`leakage.load_seen_sets`]: when given, each sample is additionally tallied
    under ``f"{group}/sp-{seen|novel}"`` and ``f"{group}/mol-{seen|novel}"`` so
    train-seen (memorized) vs novel (true generalization) accuracy is separated.
    """
    acc = MetricAccumulator()
    iterator = tqdm(loader, desc="decode") if progress else loader
    for batch in iterator:
        batch = {k: v.to(device) for k, v in batch.items()}
        results = decode_batch(model, batch, vocab, masks, cfg, mass_model,
                               adduct_legend, polarity_legend, device=device,
                               enforce_sum=enforce_sum, adduct_known=adduct_known)
        target = batch["target"].cpu().tolist()
        label_src = batch["label_source"].cpu().tolist()
        true_adduct_ids = batch["adduct"].cpu().tolist()
        for j, res in enumerate(results):
            gold_toks = [vocab.tokens[i] for i in target[j] if i != vocab.pad_id]
            gold = parse_tokens(gold_toks)
            pred = res["comp"]
            group = ls_legend[label_src[j]]
            extra_groups = None
            if seen_sets is not None:
                sp_seen, mol_seen = seen_sets
                novel_sp = repr(gold.species_key()) not in sp_seen
                novel_mol = repr(gold.molecular_key()) not in mol_seen
                extra_groups = [
                    f"{group}/sp-{'novel' if novel_sp else 'seen'}",
                    f"{group}/mol-{'novel' if novel_mol else 'seen'}",
                ]
            # adduct correctness only scored when the true adduct is known (!= <unk>)
            true_aid = int(true_adduct_ids[j])
            adduct_ok = None
            if true_aid != 0:
                adduct_ok = (res.get("adduct_id", -1) == true_aid)
            acc.add(pred, gold, res["tokens"], gold_toks, group=group,
                    mass_ok=res["mass_ok"], adduct_ok=adduct_ok,
                    extra_groups=extra_groups)
            if dump is not None:
                sp = pred.species_key() == gold.species_key()
                mol = pred.molecular_key() == gold.molecular_key()
                cls = (pred.lipid_class is not None
                       and pred.lipid_class == gold.lipid_class)
                dump.append({
                    "logprob_norm": res["logprob_norm"], "logprob": res["logprob"],
                    "ppm": res["ppm"], "mass_ok": int(res["mass_ok"]),
                    "beam_gap": res["beam_gap"], "n_peaks": res["n_peaks"],
                    "adduct": int(res.get("adduct_id", true_aid)),
                    "adduct_prob": res.get("adduct_prob", float("nan")),
                    "polarity": int(batch["polarity"][j]),
                    "n_chains": len(pred.chains),
                    "class_correct": int(cls),
                    "species_correct": int(sp), "molecular_correct": int(mol),
                    "label_source": group,
                })
    return acc


def evaluate(cfg: dict, ckpt_path: str, split: str = "val", device: str = "cuda",
             limit: int | None = None, dump_path: str | None = None,
             enforce_sum: bool = True, adduct_known: bool = False,
             seen_breakdown: bool = False, novel_only: bool = False,
             novel_key: str = "mol") -> dict:
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    vocab = Vocab.load(cfg["data"]["vocab_path"])
    proc = Path(cfg["data"]["processed_dir"])
    meta = json.loads((proc / split / "meta.json").read_text())
    adduct_legend = meta["adducts"]
    ls_legend = meta["label_source"]
    polarity_legend = meta["polarity"]

    model = build_model(cfg, len(vocab), vocab.pad_id,
                        len(meta["adducts"]), len(meta["polarity"])).to(device)
    ckpt = load_checkpoint(ckpt_path, device)
    model.load_state_dict(ckpt["model"]); model.eval()

    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))

    seen_sets = None
    if seen_breakdown:
        seen_sets = load_seen_sets(proc / "train")
        if seen_sets is None:
            raise FileNotFoundError(
                f"seen-key cache not found at {proc/'train'/'train_seen_keys.json'}; "
                "run scripts/09_build_seen_keys.py first")

    ds = LipidSpectraDataset(proc / split, vocab, augment=None,
                             max_tokens=cfg["data"]["max_tokens"])
    if novel_only:
        # restrict to the frozen, hash-verified novel benchmark (the honest cohort)
        m = load_novel_manifest(proc, split, vocab, check=True)
        if m is None:
            raise FileNotFoundError(
                f"novel manifest not found at {proc/split/'novel_manifest.json'}; "
                "run scripts/10_build_novel_manifest.py first")
        idx = m["mol_novel_rows"] if novel_key == "mol" else m["sp_novel_rows"]
        if limit:
            idx = idx[:limit]
        ds = Subset(ds, idx)
    elif limit:
        ds.n = min(ds.n, limit)
    loader = DataLoader(ds, batch_size=cfg["train"]["batch_size"], shuffle=False,
                        num_workers=2, collate_fn=partial(collate, pad_id=vocab.pad_id))

    dump = [] if dump_path else None
    acc = run_decode_eval(model, loader, vocab, masks, mass_model, adduct_legend,
                          ls_legend, cfg, device, enforce_sum=enforce_sum,
                          dump=dump, progress=True, polarity_legend=polarity_legend,
                          adduct_known=adduct_known, seen_sets=seen_sets)

    report = acc.report()
    if dump_path:
        Path(dump_path).parent.mkdir(parents=True, exist_ok=True)
        Path(dump_path).write_text(json.dumps(dump), encoding="utf-8")
    return report


def print_report(report: dict) -> None:
    print(f"\n{'group':<22}{'n':>8}{'class':>9}{'species':>9}{'molec':>9}"
          f"{'seq':>9}{'mass_ok':>9}{'adduct':>9}{'chsplit':>9}{'cdb_swp':>9}")

    def sort_key(g: str):
        # keep "all" first, then each cohort followed by its own seen/novel rows
        base = g.split("/")[0]
        return (base != "all", base, g != base, g)

    for g in sorted(report, key=sort_key):
        r = report[g]
        print(f"{g:<22}{r['n']:>8}{r['class_acc']:>9.3f}{r['species_acc']:>9.3f}"
              f"{r['molecular_acc']:>9.3f}{r['seq_exact']:>9.3f}{r['mass_ok']:>9.3f}"
              f"{r['adduct_acc']:>9.3f}{r['chain_split_acc']:>9.3f}"
              f"{r['cdb_swap_rate']:>9.3f}")
