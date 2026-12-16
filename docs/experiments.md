# STAR-VAE Experiment Guide

This guide covers supported training, generation, benchmark, and evaluation
workflows from a **source checkout**. Paths below are relative to the
repository root unless shown as environment variables from `.env`.

> **Wheel vs. source checkout:** The built wheel provides the `bmfm_sm_gen`
> library and the three console entry points (`star-vae-generate`,
> `star-vae-generate-bulk`, `star-vae-train`). It intentionally excludes
> `bmfm_sm_gen/scripts/`, `configs/`, and `examples/`. Run the commands below
> from a repository checkout after installing the environment and archives as
> described in [README.md](../README.md) and
> [docs/checkpoints_and_results.md](checkpoints_and_results.md).

Datasets are not distributed. Obtain each dataset from its provider, review its
license and access terms, and prepare the exact columns required by the
selected config. For the complete Manuscript-to-Artifact Crosswalk and
checkpoint/results installation, see [README.md](../README.md#checkpoints-and-experimental-results)
and [docs/checkpoints_and_results.md](checkpoints_and_results.md).

---

## Supported Command Boundary

The installed commands `star-vae-generate`, `star-vae-generate-bulk`, and
`star-vae-train` are the primary packaged interfaces. The standalone scripts in
`examples/` are the primary source-checkout examples.

CI (`.github/workflows/ci.yml`) runs `--help` for every installed entry point
and for a selected set of documented data-preparation and experiment scripts,
along with parser-validation checks and bounded CPU tests. This selection is
not a claim that every historical script is supported or portable.

Scripts named `exp*` or `run_*` may encode historical paths,
checkpoint assumptions, external environments, or expensive workloads. Before a
full run, inspect `--help`, supply explicit paths, run a smoke test when
available, and record the config, checkpoint digest, dataset version, seed,
logs, and attempt counts.

The supported source-script set included in this public repository is:

- `exp02_run_moses_full_metrics.py`
- `exp16_prep_stratified_tartarus.py`
- `exp16_generate_tartarus.py`
- `exp16_dock_tartarus.py`
- `exp17c_sa_score_generate.py`
- `exp17c_generate.py`
- `exp18_drugdiff_download_checkpoints.py`
- `exp19_train_ablation.py`
- `exp19_generate_ablation.py`
- `exp19_evaluate_ablation.py`

Internal scheduler wrappers and one-off local experiment scripts remain excluded
by `.gitignore`.

---

## Generation Workflows

See [examples/README.md](../examples/README.md) for the standalone random-prior,
seed-guided, and property-conditioned example CLIs.

### Bulk seed-guided VAE generation

Requires a CSV with a named SMILES column (and a cluster column when using
`--cluster-sample`):

```bash
star-vae-generate-bulk \
  --ckpt-path "$PRETRAINED_VAE_CKPT" \
  --vocab-file "$VOCAB_FILE" \
  --input-csv /path/to/seeds.csv \
  --smiles-col target_smiles \
  --output-csv "$OUTPUT_DIR/seeded_bulk.csv" \
  --num-samples 1 \
  --sampling-scheme around_mu
```

### Generic property-conditioned CVAE module

Accepts hyphenated or underscore option names. `--prior-mode auto` uses a
learned conditional prior when enabled by the checkpoint, and supports either a
single `--target-label` or label sampling via `--training-set`,
`--label-column`, and `--num-top-bins`. It does not apply classifier-free
guidance (CFG).

```bash
python -m bmfm_sm_gen.launch.run_generate_random_molecules_conditional \
  --checkpoint "$CKPT_SA_SCORE" \
  --vocab-file "$VOCAB_FILE" \
  --target-label 0.25 \
  --prior-mode auto \
  --num-samples 100 \
  --seed 101 \
  --output-file "$OUTPUT_DIR/sa_score_025.csv"
```

---

## MOSES Pretraining and Evaluation

Obtain `dataset_v1.csv` from the
[MOSES project](https://github.com/molecularsets/moses) (columns `SMILES` and
`SPLIT`; MOSES train is used for training and MOSES test for validation).

Despite the historical filename `smiles_vocab_moses.json`, the released
`vae_moses` checkpoint (`STAR-VAE-MOSES`) is a `SELFIESTokenizer` model and
uses the bundled 328-token PubChem SELFIES vocabulary (`$VOCAB_FILE`). The
28-token SMILES vocabulary is retained only as a historical asset and must not
be supplied to `vae_moses`.

```bash
export MOSES_RAW_CSV=/path/to/moses/dataset_v1.csv
export MOSES_PROCESSED_DIR="$DATA_DIR/moses_processed"
python bmfm_sm_gen/data_prep/prep_moses_selfies.py
python -m bmfm_sm_gen.launch.run_train fit \
  --config configs/model_vae_train_moses.yaml \
  --data.init_args.train_csv "$MOSES_PROCESSED_DIR/train_selfies.csv" \
  --data.init_args.val_csv "$MOSES_PROCESSED_DIR/val_selfies.csv"
```

Full MOSES metrics additionally require an independently installed upstream
MOSES environment (`molsets` does not build reliably on Python 3.11 and is not
in the STAR-VAE lock). Random-prior mode is the default; add `--conditioned`
for the distinct seed-guided benchmark.

```bash
# Activate a separately validated MOSES benchmark environment first.
python bmfm_sm_gen/scripts/exp02_run_moses_full_metrics.py \
  --ckpt "$PRETRAINED_VAE_CKPT" \
  --vocab "$VOCAB_FILE" \
  --moses-csv "$MOSES_RAW_CSV" \
  --n-gen 30000 \
  --batch-size 256 \
  --temperature 1.1 \
  --top-k 20 \
  --seed 42 \
  --output-dir "$OUTPUT_DIR/exp02_moses" \
  --n-jobs 8 \
  --device cuda
```

Use `--device cpu` if CUDA is unavailable (generation and FCD will be slower).
Random-prior generation retains one entry per decode attempt (including failed
decodes), whereas seed-guided generation retains only successful decodes. The
run manifest records requested, decoded, RDKit-valid, and submitted counts
separately. When evaluating a pre-generated CSV, pass `--requested-attempts N`
if known; MOSES `valid` reflects submitted-population validity.

---

## Custom Property-Conditioned Fine-Tuning

The template config expects separate train and validation CSVs with `selfies`
and `y_normalized_minmax` columns (override `label_columns` for custom schemas).
Training resumes automatically if `last.ckpt` exists under
`trainer.default_root_dir/checkpoints`; choose a fresh directory for a new run.

```bash
python -m bmfm_sm_gen.launch.run_train fit \
  --config configs/model_vae_zvela_label_conditioning_lora_prior_template.yaml \
  --data.init_args.train_csv /path/to/train.csv \
  --data.init_args.val_csv /path/to/validation.csv \
  --trainer.default_root_dir "$OUTPUT_DIR/cvae_custom"
```

---

## SA-Score Fine-Tuning

`prep_sa_score_minmax.py` expects a CSV with `sascore` and `selfies`, normalizes
labels to `[0, 1]`, and writes deterministic row-level train and validation
CSVs (default: 20% validation, seed 42). It does not canonicalize molecules or
audit scaffold overlap; run a separate structural overlap check if your
evaluation requires one.

```bash
export PUBCHEM_10K_SA=/path/to/pubchem_sa_sample.csv
export SA_SCORE_TRAIN_CSV="$DATA_DIR/pubchem/sa_score_minmax_train.csv"
export SA_SCORE_VAL_CSV="$DATA_DIR/pubchem/sa_score_minmax_val.csv"

python bmfm_sm_gen/data_prep/prep_sa_score_minmax.py \
  --input "$PUBCHEM_10K_SA" \
  --output-dir "$DATA_DIR/pubchem" \
  --val-fraction 0.2 \
  --seed 42

python -m bmfm_sm_gen.launch.run_train fit \
  --config configs/model_vae_sa_score_minmax_lora_prior.yaml
```

---

## Tartarus Stratified Fine-Tuning and Docking

Obtain Tartarus data from the
[Tartarus project](https://github.com/aspuru-guzik-group/tartarus).
`exp16_prep_stratified_tartarus.py` expects `tartarus_<target>_minmax.csv`
(`smiles`, `selfies`, and target score column), canonicalizes and deduplicates
before a seeded bucket-balanced split, restricts oversampling/jitter to
training, and asserts zero canonical-SMILES overlap.

```bash
python bmfm_sm_gen/scripts/exp16_prep_stratified_tartarus.py \
  --target 1syh \
  --input-dir /path/to/prepared/tartarus \
  --output-dir "$DATA_DIR/tartarus/stratified" \
  --val-fraction 0.2 \
  --seed 42

python -m bmfm_sm_gen.launch.run_train fit \
  --config configs/model_vae_1syh_stratified.yaml
```

Equivalent configs exist for `4lde` and `6y2f` (initialized from `CKPT_4LDE`
and `CKPT_6Y2F`). Non-CFG stratified generation samples standard-normal latent
vectors with percentile labels (`0` = strongest/most negative docking score,
`1` = weakest/approaching zero):

```bash
python bmfm_sm_gen/scripts/exp16_generate_tartarus.py \
  --target 1syh \
  --seed 42 \
  --checkpoint-override "$CKPT_1SYH_STRAT" \
  --label-space percentile \
  --num-samples 100 \
  --output-root "$OUTPUT_DIR/tartarus_generated"
```

Docking requires a separate Tartarus checkout, receptor assets, QVina, and Open
Babel (`obabel`, `obenergy`). QVina is external recomputation using the same
procedure that produced training labels, not an independent oracle, and scores
can be stochastic. Validate executables on a small input before scaling up:

```bash
python bmfm_sm_gen/scripts/exp16_dock_tartarus.py \
  --target 1syh \
  --seed 42 \
  --bucket high \
  --input "$OUTPUT_DIR/tartarus_generated/1syh/seed_42/high.csv" \
  --output "$OUTPUT_DIR/tartarus_docked/1syh/seed_42/high_docked.csv" \
  --tartarus-root /path/to/tartarus-checkout \
  --tartarus-env /path/to/tartarus-environment \
  --n-workers 8
```

---

## Specialized CFG Scripts

Paper-specific classifier-free guidance (CFG) sweeps live in specialized
scripts:

```bash
python bmfm_sm_gen/scripts/exp17c_sa_score_generate.py --alpha 1.0 --seed 42 --smoke-test
python bmfm_sm_gen/scripts/exp17c_generate.py --target 1syh --alpha 1.0 --seed 42 --smoke-test
```

For portable runs, pass `--checkpoint`, `--base-checkpoint`, `--vocab`, and
`--output-dir` explicitly. With `exp17c_generate.py --target all`, checkpoint
overrides must contain a literal `{target}` placeholder. Full sweeps (omitting
`--smoke-test`) request 3,003 attempts per target/seed; their `sweep.csv` files
store valid decoded molecules only while logs record attempted and valid counts
separately.

---

## Public Ablation Subset

The sanitized configs under [`configs/ablations/`](../configs/ablations/README.md)
define an executable one-factor comparison isolating the learned conditional
prior while retaining decoder FiLM conditioning. Note the mixed parser spelling
(`--smoke_test`, `--run_id`, `--n_samples`, `--generated_dir`, `--train_csv`,
`--label_col` use underscores; training uses `--output-suffix`):

```bash
python bmfm_sm_gen/scripts/exp19_train_ablation.py \
  --config configs/ablations/sa_reference_public.yaml \
  --seed 42 \
  --output-suffix _ablation

python bmfm_sm_gen/scripts/exp19_generate_ablation.py \
  --run_id ref_selfies_pubchem \
  --checkpoint "$OUTPUT_DIR/ablations/sa_reference_public_ablation/checkpoints/last.ckpt" \
  --config configs/ablations/sa_reference_public.yaml \
  --outdir "$OUTPUT_DIR/exp19/ref_selfies_pubchem" \
  --n_samples 1000 \
  --seeds 42 0 101

python bmfm_sm_gen/scripts/exp19_evaluate_ablation.py \
  --run_id ref_selfies_pubchem \
  --generated_dir "$OUTPUT_DIR/exp19/ref_selfies_pubchem" \
  --train_csv "$SA_SCORE_TRAIN_CSV" \
  --label_col y_normalized_minmax \
  --outdir "$OUTPUT_DIR/exp19/analysis" \
  --checkpoint "$OUTPUT_DIR/ablations/sa_reference_public_ablation/checkpoints/last.ckpt"
```

`--smoke_test` on training runs two steps (still requiring the config's data,
vocabulary, and pretrained checkpoint). Generation writes one row per attempt
(`attempt_id`, `smiles`, `valid`), so attempt-level validity is
`sum(valid) / len(rows)`. The legacy evaluator drops rows without an SA score
for property statistics and expects the default three seeds and three target
buckets; treat the CSV's `valid` column as the authoritative attempt record.

---

## Optional Benchmarks and Third-Party Baselines

- **GuacaMol:** Install `uv sync --frozen --extra guacamol`, acquire reference
  data, and inspect `python -m bmfm_sm_gen.launch.run_guacomol_goal_directed_benchmark --help`.
- **B3DB:** Obtain data from the [B3DB project](https://github.com/theochem/B3DB).
- **ChEMBL Measured-Activity Study:** All 72 trained STAR-VAE checkpoints
  (`ABL1`, `BRD4`, `GRL`, `hiv1protease` × `{full, nolabel, shuffled}` × 3 seeds
  × `{selected, final}`) are distributed in `star_vae_checkpoints_v1.1.0.zip`,
  and curated cohort summaries/candidates are in
  `star_vae_paper_results_v1.1.0.zip`. Raw ChEMBL dataset splits and the four
  scikit-learn QSAR `.joblib` evaluators are not redistributed.
- **Baselines (`chembed`, `FRATTVAE`, `MolGPT`, `REINVENT 4`, `DrugDiff`):**
  Require their separate upstream repositories, dependencies, weights, and
  licenses.

---

## Reproducibility & Resource Notes

- Full PubChem pretraining is multi-GPU scale; CPU generation is supported but
  slow; docking is CPU-intensive and external.
- Generation seeds control pseudorandom sampling but do not guarantee bitwise
  identity across devices, CUDA versions, or kernels.
- Always report requested attempts, valid decoded molecules, externally scored
  molecules, and successful docking rows separately; never substitute a
  valid-only denominator for an attempt-level denominator.
- Historical result directories may predate attempt-preserving scripts and may
  lack exact historical configs or training seeds (marked explicitly in
  `checkpoint_bundle.json`). Record dataset versions, split seeds, checkpoint
  digests, package versions, hardware, and CLI overrides for reproducible runs.
