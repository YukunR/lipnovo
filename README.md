# LipNovo — De Novo Lipid Identification from MS/MS

LipNovo predicts a lipid's structured identity directly from a tandem mass
(MS/MS) spectrum plus acquisition metadata. It is the lipidomics analogue of
de-novo peptide sequencing (Casanovo) and the lipid-specific LipiDetective: a
permutation-invariant **spectrum encoder** feeds an **autoregressive token
decoder** that emits the lipid as a structured sequence

```
category, class, (modifier), <SUM>, totalC, totalDB, totalOx,
    ( <CHAIN>, (prefix), C, DB, Ox )*, <EOS>
```

e.g. `GP PE <SUM> 40 6 0 <CHAIN> 18 1 0 <CHAIN> 22 5 0 <EOS>` for `PE(18:1_22:5)`.

## Why this design

The training data (`D:/TYX/LipidDatabase/out/2_curated`) is **1.27M spectra, but
~96% are in-silico** (MS-DIAL theoretical), while **val/test are ~77%
experimental on held-out lipid molecules**. The core challenge is therefore
*generalization under domain shift*, not raw fit. The model bakes in biological
priors to fight memorization of idealized fragmentation:

- **Permutation-invariant peak encoder** (no positional encoding on peaks);
  m/z is embedded with multi-scale **Fourier** features (switchable to **RoPE**).
- **Metadata conditioning tokens** — precursor m/z, adduct, polarity, collision
  energy, and normalized RT (each with a missing-value flag).
- **Unknown-adduct robustness** — in real de-novo use the polarity is known but
  the adduct is not. The encoder is trained with **adduct dropout** (the true
  adduct is hidden as `<unk>` with prob `train.adduct_dropout`), an **adduct head**
  predicts the adduct, and at inference the adduct is **inferred** by combining
  that head's prior with precursor-mass consistency over the polarity-consistent
  candidates. See "Unknown adduct" below.
- **Sum-consistency** (Σ chain C/DB/Ox = declared totals): a differentiable
  training penalty **and** a hard decode-time constraint in the grammar — every
  emitted prediction is chemically self-consistent.
- **Precursor-mass consistency**: an auxiliary neutral-mass regression head, plus
  decode-time beam reranking that penalizes candidates whose implied precursor
  m/z disagrees with the observed value (data-fit per-`(class,modifier,n_chains)`
  mass model, median error ~0 Da).
- **Grammar-constrained beam search** — the model can never emit a malformed
  sequence.
- **Spectrum augmentation** (peak dropout, m/z jitter, noise peaks) to bridge the
  in-silico → experimental gap.

A **confidence head** rescoring network returns a calibrated `P(correct)` per
identification (species- and molecular-species-level), so results can be filtered
FDR-style.

**Phase 2** (opt-in, `loss.w_recon`): a differentiable forward model that
simulates a spectrum from the predicted identity and compares it to the observed
spectrum (spectral-entropy similarity). Wired but off by default; enable only
after the baseline is validated.

## Layout

```
configs/baseline.yaml          all hyperparameters, paths, flags
src/lipnovo/
  data/   vocab, targets (token grammar parsing), preprocess, dataset
  model/  mz_encoding, encoder, decoder, grammar, lipnovo_model, confidence
  chem/   lipid_mass (composition + adduct -> theoretical m/z)
  losses.py, train.py, decode.py, evaluate.py, metrics.py, train_confidence.py
scripts/  00_build_vocab  01_preprocess  02_train  03_evaluate  04_train_confidence
data_processed/   vocab.json, class_mass.json, {train,val,test}/ npy shards
runs/             checkpoints + TensorBoard logs
```

## Environment

Conda env **`lipnovo`** (Python 3.12, torch 2.12 + CUDA 12.6, 4× RTX 4090).
Extra packages already installed: `pyyaml tqdm numpy pandas pyarrow scikit-learn
tensorboard orjson matplotlib`.

Run scripts with the env's interpreter from the project root, e.g.:

```bash
PY="C:/Users/YUKUN/miniconda3/envs/lipnovo/python.exe"
$PY scripts/00_build_vocab.py --config configs/baseline.yaml
```

## Pipeline

```bash
# 1. token vocab + per-class mass model (scans curated JSONL)
$PY scripts/00_build_vocab.py --config configs/baseline.yaml

# 2. JSONL -> compact NumPy shards (train ~165 MB)
$PY scripts/01_preprocess.py --config configs/baseline.yaml

# 3. train (single GPU; ~14 min/epoch on one RTX 4090)
$PY scripts/02_train.py --config configs/baseline.yaml
#    quick smoke:  --max-steps 400
#    resume a run: --resume runs/baseline/last.pt
#    monitor:      tensorboard --logdir runs/baseline/tb

# 4. evaluate with grammar-constrained beam search; dump preds for confidence
$PY scripts/03_evaluate.py --ckpt runs/baseline/best.pt --split val \
    --dump runs/confidence/val_preds.json
$PY scripts/03_evaluate.py --ckpt runs/baseline/best.pt --split test

# 5. train + calibrate the confidence head
$PY scripts/04_train_confidence.py --dump runs/confidence/val_preds.json
```

## Metrics

Reported per split, broken out by label source (library / in_silico / curated):

- **class_acc** — lipid class correct
- **species_acc** — class + summed `C:DB:Ox` (robust target)
- **molecular_acc** — per-chain composition (sn-order ignored)
- **seq_exact** — full token sequence
- **mass_ok** — implied precursor m/z within ppm tolerance of observed
- confidence: **ECE** + **accuracy-vs-coverage** (`runs/confidence/confidence_report.json`)

Expect strong class/species-level accuracy; per-chain (molecular-species)
resolution on median-6-peak spectra is the stretch goal.

## Unknown adduct

In real lipidomics you choose the ionization **polarity** (+/-), but the specific
**adduct** ([M+H]+ vs [M+NH4]+ vs [M+Na]+, or [M-H]- vs [M+HCOO]- vs [M+CH3COO]-)
is usually unknown — it is part of what we infer. LipNovo handles this:

- **Training** hides the true adduct from the encoder with probability
  `train.adduct_dropout` (default 0.5), feeding `<unk>` instead, while an
  `adduct_head` is always supervised with the true adduct. Polarity is never
  dropped. This trains the `<unk>` embedding and forces identification from
  spectrum + precursor m/z + polarity.
- **Inference (default, adduct unknown)** feeds `<unk>`; for each predicted
  identity it picks the adduct (among those matching the known polarity) by
  `adduct_prior_weight*log P_head(adduct) - mass_penalty*[ppm out of tol]`, so the
  observed precursor m/z disambiguates the adduct. Each prediction reports its
  inferred `adduct`, `adduct_prob`, and `ppm`.
- `decode.adduct_mode: enumerate` (optional) re-decodes conditioned on each
  candidate adduct and picks the best joint `(adduct, identity)` — stronger,
  ~k× cost.

Evaluate both regimes to quantify the cost of not knowing the adduct:

```bash
$PY scripts/03_evaluate.py --ckpt runs/baseline/best.pt --split val   # adduct inferred (realistic)
$PY scripts/03_evaluate.py --ckpt runs/baseline/best.pt --split val --adduct-known  # oracle
```

The report's `adduct` column is the adduct-prediction accuracy (scored only where
the true adduct is known). Set `train.adduct_dropout: 0` + `decode.infer_adduct:
false` to recover the original "adduct given" behaviour.

## Configuration notes

- `model.mz_encoding`: `fourier` (default) or `rope`.
- `model.use_isab`: Set-Transformer ISAB blocks (for dense spectra; off by default).
- `loss.w_sum` / `loss.w_mass`: sum- and mass-consistency weights.
- `loss.w_adduct`, `train.adduct_dropout`, `model.adduct_head`,
  `decode.infer_adduct` / `decode.adduct_mode` / `decode.adduct_prior_weight`:
  unknown-adduct handling (see "Unknown adduct").
- `decode.beam_size`, `decode.mass_rerank`, `decode.mass_ppm_tol`.
- `augment.*`: spectrum augmentation (train only).

## Monitoring & resuming

During training the run writes to `runs/baseline/`:

- **TensorBoard** — `tensorboard --logdir runs/baseline/tb`, then open the printed
  URL. Live curves: `train/{loss,ce,mass,sum,lr}`, cheap teacher-forced
  `val/{ce,tok_acc,seq_acc_tf}` (every `train.val_every` steps), and the **honest**
  beam-decode `valdecode/{species,molecular,class,seq_exact,mass_ok}` (every
  `train.decode_val_every` steps, on `train.decode_val_size` val records).
- **metrics.csv** — `runs/baseline/metrics.csv` mirrors the same numbers per row
  for quick inspection / plotting.
- **Checkpoints** — `best.pt` (highest val **species accuracy**), `last.pt`
  (latest), and kept `step_{N}.pt` snapshots every `train.ckpt_every` steps. Each
  stores full state (model + optimizer + scheduler + AMP scaler + RNG), so
  `--resume runs/baseline/last.pt` continues exactly where it stopped — the step
  counter and LR schedule pick up without a warmup spike.

Why two validation metrics? Teacher-forced accuracy (the model sees the gold
prefix) is cheap but **optimistic**; the beam-decode metric is the real de-novo
number you should trust and is what selects `best.pt`.
