"""Training loop: AMP, warmup+constant LR, grad clip, resumable checkpoints,
TensorBoard + CSV logging, and periodic real beam-decode validation."""

from __future__ import annotations

import copy
import csv
import json
import math
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from .data.vocab import Vocab
from .data.dataset import LipidSpectraDataset, PairedLipidDataset, collate, collate_pairs
from .model.lipnovo_model import build_model
from .model.grammar import GrammarMasks, load_class_chaincount
from .chem.lipid_mass import CompositionMassModel
from .evaluate import run_decode_eval
from .losses import LipNovoLoss


def _seed_worker(worker_id: int, base_seed: int) -> None:
    """Reseed each DataLoader worker's augmentation RNG distinctly.

    Without this, every worker copies the dataset with the same ``seed`` and draws
    an identical augmentation stream (correlated, low-diversity). Reseed from
    ``(base_seed, worker_id)`` so augmentation is decorrelated across workers.
    """
    import torch.utils.data as _tud
    info = _tud.get_worker_info()
    if info is not None:
        rng = np.random.default_rng([base_seed, worker_id])
        info.dataset._rng = rng
        if getattr(info.dataset, "base", None) is not None:   # PairedLipidDataset wraps base
            info.dataset.base._rng = np.random.default_rng([base_seed, worker_id, 1])


def build_loaders(cfg: dict, vocab: Vocab):
    tcfg = cfg["train"]
    proc = Path(cfg["data"]["processed_dir"])
    pair = cfg["data"].get("pair_spectra", False)
    # v5 leakage discipline: drop train rows that are leaked twins of a grouped
    # DEV/TEST component (fit-train = train minus drop_train). None => legacy.
    drop_train = None
    gsp = cfg["data"].get("grouped_split_path")
    if gsp and Path(gsp).exists():
        from .grouped_split import load_grouped_split
        gs = load_grouped_split(gsp)
        if gs and gs.get("version", 1) >= 2:
            # v6 three-axis manifest: fit-train excludes every held-out eval row
            # (all axes), mirror-leak extras, structural twins, and — for the
            # 'cleandrop' baseline — the re-mined CAR treatment set.
            from .grouped_split import fit_train_mask_v6
            treat = cfg["data"].get("car_fit_treatment", "cleanCAR")
            n_tr = int(gs["n"]["train"])
            keep_mask = fit_train_mask_v6(gs, "train", n_tr, treat)
            drop_train = np.where(~keep_mask)[0].tolist()
            print(f"[grouped-split v2/{treat}] fit-train excludes {len(drop_train)} "
                  f"train rows (held-out + treatment)")
        else:
            drop_train = gs.get("drop_train") if gs else None
            if drop_train:
                print(f"[grouped-split] fit-train excludes {len(drop_train)} leaked-twin train rows")
    if pair:
        train_ds = PairedLipidDataset(proc / "train", vocab, augment=cfg["augment"],
                                      max_tokens=cfg["data"]["max_tokens"], seed=tcfg["seed"],
                                      pair_dropout=cfg["data"].get("pair_dropout", 0.0),
                                      exclude_rows=drop_train)
        train_coll = partial(collate_pairs, pad_id=vocab.pad_id)
    else:
        train_ds = LipidSpectraDataset(proc / "train", vocab, augment=cfg["augment"],
                                       max_tokens=cfg["data"]["max_tokens"], seed=tcfg["seed"])
        if drop_train:
            keep = np.setdiff1d(np.arange(train_ds.n), np.asarray(drop_train, dtype=np.int64))
            train_ds = Subset(train_ds, keep.tolist())
        train_coll = partial(collate, pad_id=vocab.pad_id)
    # val/decode stay SINGLE-MODE (flat) — the regression guard + honest single-mode metric.
    val_ds = LipidSpectraDataset(proc / "val", vocab, augment=None,
                                 max_tokens=cfg["data"]["max_tokens"])
    coll = partial(collate, pad_id=vocab.pad_id)
    train_loader = DataLoader(
        train_ds, batch_size=tcfg["batch_size"], shuffle=True, drop_last=True,
        num_workers=tcfg["num_workers"], collate_fn=train_coll, pin_memory=True,
        persistent_workers=tcfg["num_workers"] > 0,
        worker_init_fn=partial(_seed_worker, base_seed=tcfg["seed"]))
    val_loader = DataLoader(
        val_ds, batch_size=tcfg["batch_size"], shuffle=False,
        num_workers=2, collate_fn=coll, pin_memory=True)
    # fixed val subset for the slower real-decode metric (comparable across steps).
    # UPDATE 4: use a fixed-seed RANDOM sample, not range(sub_n) — the first 512 val
    # rows are 100% `library` (zero `curated`/MassSpecGym), so range(512) hid the
    # curated collapse entirely. A random sample is representative (~22% curated).
    sub_n = min(tcfg.get("decode_val_size", 512), len(val_ds))
    sub_idx = np.random.default_rng(tcfg["seed"]).permutation(len(val_ds))[:sub_n]
    decode_loader = DataLoader(
        Subset(val_ds, sub_idx.tolist()), batch_size=tcfg["batch_size"],
        shuffle=False, num_workers=2, collate_fn=coll, pin_memory=True)
    return train_loader, val_loader, decode_loader


def lr_lambda(step: int, warmup: int, total_steps: int | None = None,
              min_ratio: float = 0.0) -> float:
    """Linear warmup, then either constant (default) or cosine decay to min_ratio.

    Cosine decay activates only when ``total_steps`` is given (> warmup); otherwise
    LR stays flat after warmup (legacy/baseline behaviour). The constant-LR plateau
    is the documented cause of the baseline's "wasted epochs", so the full retrain
    enables cosine via ``train.lr_decay``.
    """
    if step < warmup:
        return step / max(warmup, 1)
    if not total_steps or total_steps <= warmup:
        return 1.0
    prog = min(max((step - warmup) / max(total_steps - warmup, 1), 0.0), 1.0)
    cos = 0.5 * (1.0 + math.cos(math.pi * prog))
    return min_ratio + (1.0 - min_ratio) * cos


def param_groups(model, weight_decay: float):
    """Two AdamW groups: decay the weight matrices, exempt 1-D params
    (LayerNorm/bias) and embeddings — standard practice so decay regularizes
    only the dense projections, not normalization scales or token vectors."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim <= 1 or "emb" in name.lower() or name.endswith("_token") \
                or name.endswith("_missing"):
            no_decay.append(p)
        else:
            decay.append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _set_modes(model) -> None:
    """``model.train()`` but keep a frozen backbone in eval() so its dropout/norm
    stay deterministic — otherwise frozen-backbone training (only class_head learns)
    would make decode non-deterministic and break the lambda=0 byte-identity guard.
    Call this anywhere ``model.train()`` would be used in the training path."""
    model.train()
    if getattr(model, "_freeze_backbone", False):
        for name, mod in model.named_children():
            if name != "class_head":
                mod.eval()


def _class_aux(cfg: dict, vocab: Vocab, meta: dict):
    """Build (n_classes, class_vocab_ids, class_freq_weight) for the class-prior head.

    Includes the canonical class-legend check: meta['classes'] (the preprocess
    legend the head/loss index by) must be exactly the vocab role_class token set,
    and class_vocab_ids must round-trip to those tokens. Fails fast on drift/reorder.
    class_freq_weight (inverse-frequency / effective-number, mean 1.0) is built only
    when loss.class_balanced is set (the GPU-2 ablation arm); else None.
    """
    classes = meta["classes"]
    n_classes = len(classes)
    cvids = torch.tensor([vocab.stoi[c] for c in classes], dtype=torch.long)
    assert set(cvids.tolist()) == vocab.id_set(vocab.role_class), \
        "class legend mismatch: meta['classes'] != vocab.role_class"
    assert all(vocab.tokens[int(cvids[i])] == classes[i] for i in range(n_classes)), \
        "class_vocab_ids do not round-trip to meta['classes']"
    cfw = None
    if cfg["loss"].get("class_balanced", False):
        cid = np.asarray(np.load(Path(cfg["data"]["processed_dir"]) / "train" / "class_id.npy"))
        counts = np.bincount(cid, minlength=n_classes).astype(np.float64)
        beta = float(cfg["loss"].get("class_freq_beta", 0.999))
        eff = (1.0 - beta) / (1.0 - np.power(beta, np.maximum(counts, 1.0)))
        cfw = torch.tensor(eff / eff.mean(), dtype=torch.float32)
    return n_classes, cvids, cfw


@torch.no_grad()
def quick_val(model, loss_fn, loader, device, pad_id, max_batches=20):
    """Cheap, optimistic teacher-forced validation (loss + token/seq accuracy)."""
    model.eval()
    tot_ce = correct = tot_tok = seq_total = seq_correct = 0
    i = -1
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        batch = to_device(batch, device)
        out = model(batch)
        ld = loss_fn(out, batch, step=10**9)
        tot_ce += float(ld["ce"])
        pred = out["logits"].argmax(-1)
        tgt = batch["target"]
        mask = tgt != pad_id
        correct += int(((pred == tgt) & mask).sum())
        tot_tok += int(mask.sum())
        seq_ok = ((pred == tgt) | ~mask).all(dim=1)
        seq_correct += int(seq_ok.sum()); seq_total += tgt.shape[0]
    _set_modes(model)
    return {"val_ce": tot_ce / max(min(max_batches, i + 1), 1),
            "val_tok_acc": correct / max(tot_tok, 1),
            "val_seq_acc_tf": seq_correct / max(seq_total, 1)}


def decode_val(model, decode_loader, vocab, masks, mass_model, meta, cfg, device):
    """Honest de-novo validation: grammar-constrained beam decode on a subset.

    Uses the realistic setting (adduct unknown -> inferred), so the number
    reflects deployment, and reports adduct accuracy too.
    """
    acc = run_decode_eval(model, decode_loader, vocab, masks, mass_model,
                          meta["adducts"], meta["label_source"], cfg, device,
                          enforce_sum=True, progress=False,
                          polarity_legend=meta["polarity"], adduct_known=False)
    _set_modes(model)                   # beam_search flipped to eval()
    r = acc.report().get("all", {})
    return {"species": r.get("species_acc", 0.0),
            "molecular": r.get("molecular_acc", 0.0),
            "class": r.get("class_acc", 0.0),
            "seq_exact": r.get("seq_exact", 0.0),
            "mass_ok": r.get("mass_ok", 0.0),
            "adduct": r.get("adduct_acc", 0.0)}


# --------------------------------------------------------------------------- #
# checkpointing
# --------------------------------------------------------------------------- #
def save_ckpt(path: Path, model, opt, sched, scaler, step, best_species, cfg, meta):
    """Persist full training state so a run can resume exactly."""
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "scaler": scaler.state_dict(),
        "step": step,
        "best_species": best_species,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy_rng": np.random.get_state(),
        "cfg": cfg, "meta": meta,
    }, path)


def load_weights_only(path, model, device):
    """Warm start: load ONLY model weights (fresh optimizer + LR schedule, step 0).
    Use to continue from a prior checkpoint while re-running a full warmup→cosine LR
    cycle on (possibly changed) data — e.g. after the single-mode-breadth fix."""
    ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck.get("model", ck)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[init-from] missing={list(missing)} unexpected={list(unexpected)}")
    print(f"Warm start from {path}: weights loaded, fresh optimizer + LR schedule (step 0)")


def load_for_resume(path, model, opt, sched, scaler, device):
    """Restore full state from a checkpoint; return (start_step, best_species)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    if "optimizer" in ck:
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["torch_rng"].cpu() if torch.is_tensor(ck["torch_rng"])
                            else ck["torch_rng"])
        if ck.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in ck["cuda_rng"]])
        if ck.get("numpy_rng") is not None:
            np.random.set_state(ck["numpy_rng"])
        print(f"Resumed from {path} at step {ck['step']} "
              f"(best species {ck.get('best_species', 0.0):.4f})")
        return int(ck["step"]), float(ck.get("best_species", 0.0))
    print(f"Loaded weights only from {path} (no optimizer state); starting at step 0")
    return 0, 0.0


# --------------------------------------------------------------------------- #
# csv logging
# --------------------------------------------------------------------------- #
CSV_FIELDS = ["step", "lr", "spec_per_s", "train_loss", "train_ce",
              "val_ce", "val_tok_acc", "val_seq_acc_tf",
              "decode_species", "decode_molecular", "decode_class",
              "decode_seq_exact", "decode_mass_ok", "decode_adduct"]


def _csv_append(path: Path, row: dict):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in CSV_FIELDS})


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def train(cfg: dict, max_steps: int | None = None, device: str = "cuda",
          resume: str | None = None, init_from: str | None = None) -> None:
    tcfg = cfg["train"]
    torch.manual_seed(tcfg["seed"])
    out_dir = Path(tcfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    vocab = Vocab.load(cfg["data"]["vocab_path"])
    meta = json.loads((Path(cfg["data"]["processed_dir"]) / "train" / "meta.json").read_text())
    n_adducts, n_polarity = len(meta["adducts"]), len(meta["polarity"])

    train_loader, val_loader, decode_loader = build_loaders(cfg, vocab)
    n_classes, class_vocab_ids, class_freq_weight = _class_aux(cfg, vocab, meta)
    model = build_model(cfg, len(vocab), vocab.pad_id, n_adducts, n_polarity,
                        n_classes=n_classes, class_vocab_ids=class_vocab_ids).to(device)
    # Frozen-backbone class-head training (CAR->FA / PC->SPB v1): only class_head
    # learns; encoder/decoder/aux heads stay bit-identical to the warm-start, so
    # decode at class_prior_lambda=0 is byte-identical to the base checkpoint. Freeze
    # BEFORE the optimizer so param_groups (skips requires_grad=False) trains the head
    # alone. requires_grad flags survive the later warm-start load_state_dict.
    if cfg["model"].get("freeze_backbone", False):
        model._freeze_backbone = True
        for name, mod in model.named_children():
            if name != "class_head":
                mod.requires_grad_(False)
        ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[freeze] backbone frozen; training class_head only ({ntr/1e3:.1f}K params)")
    print(f"Model params: {sum(p.numel() for p in model.parameters())/1e6:.1f}M "
          f"| device {device} | vocab {len(vocab)}")

    int_value = torch.tensor(vocab.int_value, dtype=torch.float32)
    # Lever A: mark category/class ("identity") token ids for class-CE upweighting.
    class_token_mask = torch.zeros(len(vocab), dtype=torch.float32)
    for i in vocab.id_set(vocab.role_category | vocab.role_class):
        class_token_mask[i] = 1.0
    # v5: resolve the generalized hard-negative margin pairs (names -> the train
    # legend indices the class head/query are trained in). Default = none.
    _legend = {c: i for i, c in enumerate(meta["classes"])}
    _default_m = float(cfg["loss"].get("car_fa_margin", 2.0))
    margin_pairs = []
    for pair in (cfg["loss"].get("class_margin_pairs") or []):
        a, b = pair[0], pair[1]
        mrg = float(pair[2]) if len(pair) > 2 else _default_m
        if a in _legend and b in _legend:
            margin_pairs.append((_legend[a], _legend[b], mrg))
    loss_fn = LipNovoLoss(vocab.pad_id, int_value, cfg["loss"],
                          tcfg["label_smoothing"],
                          class_token_mask=class_token_mask,
                          class_freq_weight=class_freq_weight,
                          car_idx=(meta["classes"].index("CAR") if "CAR" in meta["classes"] else None),
                          fa_idx=(meta["classes"].index("FA") if "FA" in meta["classes"] else None),
                          class_margin_pairs=(margin_pairs or None)).to(device)
    opt = torch.optim.AdamW(param_groups(model, tcfg["weight_decay"]),
                            lr=tcfg["lr"], betas=(0.9, 0.98))
    # cosine decay to lr_min_ratio over (lr_decay_steps or the effective max_steps,
    # honoring a --max-steps override) when enabled; else flat after warmup (legacy).
    eff_max_steps = max_steps or tcfg["max_steps"]
    decay_total = (tcfg.get("lr_decay_steps") or eff_max_steps) \
        if tcfg.get("lr_decay", False) else None
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, partial(lr_lambda, warmup=tcfg["warmup_steps"],
                     total_steps=decay_total,
                     min_ratio=tcfg.get("lr_min_ratio", 0.0)))
    scaler = torch.amp.GradScaler("cuda", enabled=tcfg["amp"])

    # real-decode validation tools
    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))

    step, best_species = 0, 0.0
    resume = resume or tcfg.get("resume")
    init_from = init_from or tcfg.get("init_from")
    if resume:
        step, best_species = load_for_resume(resume, model, opt, sched, scaler, device)
        if init_from:
            print("[warn] both resume and init_from given; using resume (ignoring init_from)")
    elif init_from:
        load_weights_only(init_from, model, device)   # warm start: fresh optimizer + LR

    writer = SummaryWriter(str(out_dir / "tb"))
    csv_path = out_dir / "metrics.csv"
    max_steps = max_steps or tcfg["max_steps"]
    accum = tcfg["grad_accum"]
    t0 = time.time()
    _set_modes(model)
    opt.zero_grad(set_to_none=True)

    done = False
    adrop = tcfg.get("adduct_dropout", 0.0)
    pdrop = tcfg.get("polarity_dropout", 0.0)
    while not done:
        for batch in train_loader:
            batch = to_device(batch, device)
            if adrop > 0:  # hide the true adduct from the encoder with prob adrop
                drop = torch.rand(batch["adduct_in"].shape, device=device) < adrop
                batch["adduct_in"] = torch.where(
                    drop, torch.zeros_like(batch["adduct_in"]), batch["adduct_in"])
            if pdrop > 0:  # hide polarity (->unknown=0) with prob pdrop so the decoder
                # reads the spectrum instead of the polarity->in-silico-domain shortcut
                # (UPDATE 4: positive token alone collapses messy curated 0.736->0.182).
                # Works for both single ([B]) and paired ([B,S]) polarity tensors.
                drop = torch.rand(batch["polarity"].shape, device=device) < pdrop
                batch["polarity"] = torch.where(
                    drop, torch.zeros_like(batch["polarity"]), batch["polarity"])
            with torch.amp.autocast("cuda", enabled=tcfg["amp"]):
                out = model(batch)
                ld = loss_fn(out, batch, step)
                loss = ld["loss"] / accum
            scaler.scale(loss).backward()

            if (step + 1) % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["clip_grad"])
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()

            lv = {k: float(ld[k].detach()) for k in
                  ("loss", "ce", "mass", "sum", "adduct", "adduct_acc",
                   "class_head", "class_head_acc", "car_fa_margin")}
            rate = (step + 1) * tcfg["batch_size"] / (time.time() - t0)

            if step % tcfg["log_every"] == 0:
                print(f"step {step:>7} | loss {lv['loss']:.4f} ce {lv['ce']:.4f} "
                      f"mass {lv['mass']:.4f} sum {lv['sum']:.4f} "
                      f"add {lv['adduct']:.3f} (acc {lv['adduct_acc']:.3f}) "
                      f"cls {lv['class_head']:.3f} (acc {lv['class_head_acc']:.3f}) "
                      f"mgn {lv['car_fa_margin']:.3f} "
                      f"| lr {sched.get_last_lr()[0]:.2e} "
                      f"| {rate:.0f} spec/s")
                for k in ("loss", "ce", "mass", "sum", "adduct", "adduct_acc",
                          "class_head", "class_head_acc", "car_fa_margin"):
                    writer.add_scalar(f"train/{k}", lv[k], step)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], step)

            run_cheap = step > 0 and step % tcfg["val_every"] == 0
            run_decode = step > 0 and step % tcfg["decode_val_every"] == 0
            if run_cheap or run_decode:
                row = {"step": step, "lr": sched.get_last_lr()[0],
                       "spec_per_s": int(rate), "train_loss": lv["loss"],
                       "train_ce": lv["ce"]}
                if run_cheap:
                    vm = quick_val(model, loss_fn, val_loader, device, vocab.pad_id)
                    for k, v in vm.items():
                        writer.add_scalar(f"val/{k}", v, step)
                    row.update(vm)
                    print(f"  [val] ce {vm['val_ce']:.4f} tok_acc {vm['val_tok_acc']:.4f} "
                          f"seq_acc(tf) {vm['val_seq_acc_tf']:.4f}")
                if run_decode:
                    dm = decode_val(model, decode_loader, vocab, masks, mass_model,
                                    meta, cfg, device)
                    for k, v in dm.items():
                        writer.add_scalar(f"valdecode/{k}", v, step)
                    row.update({f"decode_{k}": v for k, v in dm.items()})
                    print(f"  [decode] species {dm['species']:.4f} "
                          f"molecular {dm['molecular']:.4f} class {dm['class']:.4f} "
                          f"seq {dm['seq_exact']:.4f} adduct {dm['adduct']:.4f}")
                    if dm["species"] > best_species:
                        best_species = dm["species"]
                        save_ckpt(out_dir / "best.pt", model, opt, sched, scaler,
                                  step, best_species, cfg, meta)
                        print(f"  -> new best.pt (species {best_species:.4f})")
                _csv_append(csv_path, row)

            if step > 0 and step % tcfg["ckpt_every"] == 0:
                save_ckpt(out_dir / "last.pt", model, opt, sched, scaler, step,
                          best_species, cfg, meta)
                if tcfg.get("keep_periodic", True):
                    save_ckpt(out_dir / f"step_{step}.pt", model, opt, sched, scaler,
                              step, best_species, cfg, meta)

            step += 1
            if step >= max_steps:
                done = True
                break

    save_ckpt(out_dir / "last.pt", model, opt, sched, scaler, step, best_species, cfg, meta)
    writer.close()
    print(f"Done. {step} steps in {(time.time()-t0)/60:.1f} min. "
          f"Best val species acc {best_species:.4f}.")


# --------------------------------------------------------------------------- #
# GRPO / MRT sequence-level fine-tuning (Phase 2)
# --------------------------------------------------------------------------- #
def train_grpo(cfg: dict, max_steps: int | None = None, device: str = "cuda",
               resume: str | None = None, init_from: str | None = None) -> None:
    """Fine-tune the Phase-1 policy under the deployed single-mode A1 decode with a
    grammar+mass-constrained sampling reward (see :mod:`grpo`). Reuses the same
    loaders/optimizer/checkpointing; the inner update is :func:`grpo.grpo_step`.
    Requires ``data.pair_spectra: false`` (flat single-mode batches)."""
    from .grpo import grpo_step
    tcfg = cfg["train"]
    gcfg = cfg.get("grpo", {})
    torch.manual_seed(tcfg["seed"])
    out_dir = Path(tcfg["out_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device if torch.cuda.is_available() else "cpu")

    vocab = Vocab.load(cfg["data"]["vocab_path"])
    meta = json.loads((Path(cfg["data"]["processed_dir"]) / "train" / "meta.json").read_text())
    n_adducts, n_polarity = len(meta["adducts"]), len(meta["polarity"])
    if cfg["data"].get("pair_spectra", False):
        raise ValueError("GRPO requires data.pair_spectra: false (flat single-mode rollouts)")

    train_loader, val_loader, decode_loader = build_loaders(cfg, vocab)
    model = build_model(cfg, len(vocab), vocab.pad_id, n_adducts, n_polarity).to(device)

    int_value = torch.tensor(vocab.int_value, dtype=torch.float32)
    class_token_mask = torch.zeros(len(vocab), dtype=torch.float32)
    for i in vocab.id_set(vocab.role_category | vocab.role_class):
        class_token_mask[i] = 1.0
    loss_fn = LipNovoLoss(vocab.pad_id, int_value, cfg["loss"],
                          tcfg["label_smoothing"],
                          class_token_mask=class_token_mask).to(device)

    masks = GrammarMasks(vocab, load_class_chaincount(cfg))
    mass_model = CompositionMassModel.load(cfg["data"]["class_mass_path"],
                                           cfg["data"].get("class_exact_mass_path"))

    init_from = init_from or tcfg.get("init_from")
    if init_from:
        load_weights_only(init_from, model, device)
    else:
        print("[grpo][warn] no init_from: GRPO from a random policy will not learn.")

    # Optionally freeze the adduct head: GRPO encodes with adduct_in=<unk> and the
    # mass reward is satisfiable by a wrong-adduct/wrong-species pair, which drifts
    # the head that feeds A1's mass_ctx. Freezing pins the head to the reference
    # (the encoder still co-trains through it via the adduct CE anchor).
    if gcfg.get("freeze_adduct_head", False) and getattr(model, "adduct_head", None) is not None:
        for p in model.adduct_head.parameters():
            p.requires_grad_(False)
        print("[grpo] adduct_head frozen (protects the A1 adduct prior)")

    # frozen reference policy = a snapshot of the warm-started weights (for KL)
    ref_model = copy.deepcopy(model).to(device).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(param_groups(model, tcfg["weight_decay"]),
                            lr=tcfg["lr"], betas=(0.9, 0.98))
    eff_max_steps = max_steps or tcfg["max_steps"]
    decay_total = (tcfg.get("lr_decay_steps") or eff_max_steps) \
        if tcfg.get("lr_decay", False) else None
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, partial(lr_lambda, warmup=tcfg["warmup_steps"], total_steps=decay_total,
                     min_ratio=tcfg.get("lr_min_ratio", 0.0)))
    scaler = torch.amp.GradScaler("cuda", enabled=False)   # GRPO runs in fp32

    print(f"GRPO: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params "
          f"| device {device} | G={gcfg.get('group', 6)} batch={tcfg['batch_size']} "
          f"| base={init_from}")

    writer = SummaryWriter(str(out_dir / "tb"))
    csv_path = out_dir / "metrics.csv"
    max_steps = max_steps or tcfg["max_steps"]
    step, best_species = 0, 0.0
    t0 = time.time()
    opt.zero_grad(set_to_none=True)

    done = False
    while not done:
        for batch in train_loader:
            batch = to_device(batch, device)
            total, m = grpo_step(model, ref_model, batch, vocab, masks, cfg, mass_model,
                                 meta["adducts"], meta["polarity"], loss_fn, device, gcfg, step)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["clip_grad"])
            opt.step(); opt.zero_grad(set_to_none=True); sched.step()

            if step % tcfg["log_every"] == 0:
                rate = (step + 1) * tcfg["batch_size"] / (time.time() - t0)
                print(f"step {step:>6} | loss {m['loss']:.4f} pg {m['pg']:.4f} "
                      f"kl {m['kl']:.4f} ce {m['ce']:.4f} | R {m['reward']:.3f} "
                      f"Rbest {m['reward_best']:.3f} mol {m['mol_hit']:.3f} "
                      f"reach {m['reachable']:.3f} use {m['groups_used']:.3f} "
                      f"| lr {sched.get_last_lr()[0]:.2e} | {rate:.0f} spec/s")
                for k, v in m.items():
                    writer.add_scalar(f"grpo/{k}", v, step)
                writer.add_scalar("grpo/lr", sched.get_last_lr()[0], step)

            if step > 0 and step % tcfg["decode_val_every"] == 0:
                dm = decode_val(model, decode_loader, vocab, masks, mass_model,
                                meta, cfg, device)
                for k, v in dm.items():
                    writer.add_scalar(f"valdecode/{k}", v, step)
                print(f"  [decode] species {dm['species']:.4f} molecular {dm['molecular']:.4f} "
                      f"class {dm['class']:.4f} seq {dm['seq_exact']:.4f}")
                row = {"step": step, "lr": sched.get_last_lr()[0],
                       "train_loss": m["loss"], "train_ce": m["ce"]}
                row.update({f"decode_{k}": v for k, v in dm.items()})
                _csv_append(csv_path, row)
                if dm["species"] > best_species:
                    best_species = dm["species"]
                    save_ckpt(out_dir / "best.pt", model, opt, sched, scaler,
                              step, best_species, cfg, meta)
                    print(f"  -> new best.pt (species {best_species:.4f})")

            if step > 0 and step % tcfg["ckpt_every"] == 0:
                save_ckpt(out_dir / "last.pt", model, opt, sched, scaler, step,
                          best_species, cfg, meta)
                if tcfg.get("keep_periodic", True):
                    save_ckpt(out_dir / f"step_{step}.pt", model, opt, sched, scaler,
                              step, best_species, cfg, meta)

            step += 1
            if step >= max_steps:
                done = True
                break

    save_ckpt(out_dir / "last.pt", model, opt, sched, scaler, step, best_species, cfg, meta)
    writer.close()
    print(f"GRPO done. {step} steps in {(time.time()-t0)/60:.1f} min. "
          f"Best val species acc {best_species:.4f}.")
