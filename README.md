# STAR-VAE: A Scalable Latent-Variable Transformer for Controllable Molecular Generation

[![CI](https://github.com/BiomedSciAI/STAR-VAE/actions/workflows/ci.yml/badge.svg)](https://github.com/BiomedSciAI/STAR-VAE/actions/workflows/ci.yml)
[![License: OpenMDW-1.0](https://img.shields.io/badge/License-OpenMDW--1.0-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![arXiv](https://img.shields.io/badge/arXiv-2511.02769-b31b1b.svg)](https://arxiv.org/abs/2511.02769)

STAR-VAE is a SELFIES Transformer variational autoencoder for molecular
generation. The main model (`STAR-VAE-PubChem`, 89.18M parameters) uses a
12-layer bidirectional encoder, a 12-layer autoregressive decoder, and a
256-dimensional latent space. Property-conditioned models add FiLM modulation,
LoRA fine-tuning, and optionally a learned conditional prior $p_\theta(z\mid y)$.

> **Research software notice:** Generated molecules are not guaranteed to be
> valid, synthesizable, safe, active, or suitable for clinical use. Decoding
> and chemistry parsing can still fail, so reported validity must state its
> attempt-level denominator.

## Generation Modes

| Mode | Latent source | Conditioning |
|---|---|---|
| **Random-prior VAE** | $z \sim \mathcal{N}(0, I)$ | None |
| **Seed-guided VAE** | Encode a supplied molecule and perturb its latent mean | Structural seed only |
| **Property-conditioned CVAE** | $p_\theta(z \mid y)$ when enabled by the checkpoint, else $\mathcal{N}(0, I)$ | Target label supplied to the decoder (and prior/posterior when enabled) |

`examples/generate_conditional.py` supports `--prior-mode auto|conditional|standard`
and optional seed-guided + property-conditioned generation. Classifier-free
guidance (CFG) is separate and lives in specialized experiment scripts
(`bmfm_sm_gen/scripts/exp17c_*_generate.py`).

## Installation & Environment

**Supported environment:** Linux, CPython 3.11 (`>=3.11,<3.12`), PyTorch 2.1.0 +
torchvision 0.16.0. CUDA is strongly recommended for generation and required for
practical training. CI tests the locked CPython 3.11 environment on
`ubuntu-latest` (compilation, entry-point help checks, documented CLI checks,
and bounded CPU tests).

```bash
git clone https://github.com/BiomedSciAI/STAR-VAE.git
cd STAR-VAE
uv sync --frozen
source .venv/bin/activate
cp .env.example .env
source .env
```

`.env` resolves `STAR_VAE_ROOT` from its own location and defines portable
relative defaults (`CHECKPOINT_DIR`, `PAPER_RESULTS_DIR`, `DATA_DIR`,
`OUTPUT_DIR`, `VOCAB_FILE`, `PRETRAINED_VAE_CKPT`, etc.) with ClearML disabled
by default. Source `.env` in your shell before running commands.

Optional extras (combine freely with `--extra ...`):

| Extra | Installs |
|---|---|
| `--extra dev` | `pytest`, `ruff`, `coverage`, Jupyter, profiling utilities |
| `--extra analysis` | `PyYAML`, `altair` analysis utilities |
| `--extra guacamol` | `guacamol`, `cma` benchmark support |
| `--extra web` | Streamlit web application |
| `--extra clearml` | Optional ClearML experiment tracking (`CLEARML_ENABLE=true`) |

For a platform-specific CUDA build, follow the
[PyTorch installation instructions](https://pytorch.org/get-started/locally/)
while keeping the pinned versions.

## Checkpoints and Experimental Results

Both v1.1.0 archives are distributed as standalone ZIPs verified against the
version-controlled manifests committed in this repository
(`checkpoint_bundle.json`, `checkpoints.sha256`, `paper_results_bundle.json`,
`paper_results.sha256`). Browser download is required; the installers verify
archive and per-file SHA-256 digests and extract into the canonical directories
without overwriting non-empty destinations.

| Archive | Size (ZIP / Extracted) | Contents | Download & Install |
|---|---|---|---|
| `star_vae_checkpoints_v1.1.0.zip` | 8.05 GB / 8.84 GB | **212 trained models** (44 full `.ckpt` + 168 base-referenced `.delta.pt`) + 6 vocab/mask JSONs | Download from https://ibm.box.com/v/star-vae-checkpoints → `bash scripts/install_checkpoints.sh` |
| `star_vae_paper_results_v1.1.0.zip` | 10.82 MB / 49.14 MB | **925 curated files** (`00_`–`05_` study folders, `START_HERE.md`, `DISPLAY_CROSSWALK.csv`) | Download from https://ibm.box.com/v/star-vae-paper-results → `bash scripts/install_paper_results.sh` |

- **Checkpoint SHA-256:** `599b77e865ca6d4e9f69aa2b279d334b114fc4f3a80093c20264714fde74fda9`
- **Results SHA-256:** `05cc52a5421b66ba9010dba1b2c90bcb6a369cf430cc910420676dac6eab3e78`
- **`.delta.pt` models load directly:** `CVAELightningModule.load_from_checkpoint(...)`
  and `examples/generate_conditional.py` verify base/reconstructed SHA-256
  digests and merge delta tensors in memory against `vae_pubchem80m/last.ckpt`.
  Pass `--materialize-deltas <study|all>` to `install_checkpoints.sh` or run
  `scripts/materialize_delta_checkpoint.py` if you need standalone `.ckpt` files.
- **Excluded from public archives:** Third-party datasets, third-party baseline
  weights/environments, raw generated-molecule CSV dumps, and the four
  scikit-learn Measured-Activity QSAR `*_final_model.joblib` surrogates.
- **Trust warning:** PyTorch checkpoints can contain pickle data and may execute
  code on load. Load only verified files from trusted sources (see
  [.github/SECURITY.md](.github/SECURITY.md)).

### Manuscript-to-Artifact Crosswalk

Inside `paper_results/controlled_studies/`, start with `START_HERE.md` or
`DISPLAY_CROSSWALK.csv` to jump from any manuscript or SI display item to its
results and companion checkpoints. See
[docs/checkpoints_and_results.md](docs/checkpoints_and_results.md) for the full
model inventory, route/schedule slugs, canonical directory trees, and v1.1.0
verification record.

| Manuscript Study / Topic | Manuscript Displays | Curated Results (`paper_results/controlled_studies/`) | Checkpoints (`checkpoints/`) |
|---|---|---|---|
| **Experiment Configs, Environment & Splits** | Table 1 | `00_environment_and_splits/` | `vae_pubchem80m/`, `vae_moses/`, `controlled_studies/vocabs/` |
| **Unconditional & Seed-Guided Benchmarks** (72-pos reruns, overlap, rediscovery) | Tables 2–3, Tables S3, S8 | `01_unconditional_and_seed_guided/{seed_72_standardized,pretraining_overlap,stratified_rediscovery}/` | `vae_pubchem80m/`, `vae_moses/` |
| **Public-Checkpoint Baselines** (`chembed`, conditional `FRATTVAE`) | Table 4, Tables S5–S6 | `01_unconditional_and_seed_guided/public_baselines/` | `vae_pubchem80m/` |
| **Representation Study** (`STAR-VAE-Small-SELFIES` vs. `STAR-VAE-Small-SMILES`) | Tables 2, 5, Tables S4, S15 | `01_unconditional_and_seed_guided/representation_moses_pretrain/`, `02_sa_conditioning_and_schedules/representation_sa_adaptation/` | `controlled_studies/representation/{moses_pretrain,sa_adapted}/` |
| **Conditioning Factorial & Pooling/Guidance Sensitivity** (`No-label`…`Full`, $\alpha=1,3$, all-pos vs. nonpadding) | Table 5, Figs. 2 & 4, Tables S9–S10 | `02_sa_conditioning_and_schedules/{conditioning_factorial,guidance_and_pooling_sensitivity}/` | `controlled_studies/sa_conditioning/`, `controlled_studies/sa_pooling_sensitivity/` |
| **SA Baseline Comparison & Historical Configuration Study** (`MolGPT`/`REINVENT 4`/`DrugDiff`, `SA-Ref`) | Table 6, Fig. 3, Tables S7, S11 | `05_audits_and_reconciliation/` | `cvae_sa_score/`, `ablations/` |
| **Adaptation-Schedule Study** (`Joint`, `Staged-Freeze`, `Cond-Only`, `Staged-Joint`; $\alpha=1,3$) | Table 7, Table S12 | `02_sa_conditioning_and_schedules/adaptation_schedules/` | `controlled_studies/sa_schedules/` |
| **Measured-Activity Study** (Unified A30 cohort: `Full`, `No-label`, `Shuffled-label`, `Backbone` + SI candidates + QSAR metrics) | Table 8, Tables S13–S14 | `03_chembl_bioactivity/` | `controlled_studies/chembl_bioactivity/` |
| **Focused Tartarus Docking & smina Rescoring** | Fig. 3, Table S16 | `04_docking_and_rescoring/` | `cvae_{1syh,4lde,6y2f}*/` |

## Quick Start

Run from the repository root after `source .env` and installing checkpoints:

```bash
# 1. Random-prior VAE generation
python examples/generate_unconditional.py \
  --checkpoint "$PRETRAINED_VAE_CKPT" \
  --vocab "$VOCAB_FILE" \
  --num-samples 32 --seed 42 \
  --output "$OUTPUT_DIR/random.csv"

# 2. Seed-guided VAE generation
python examples/generate_unconditional.py \
  --checkpoint "$PRETRAINED_VAE_CKPT" \
  --vocab "$VOCAB_FILE" \
  --input-smiles "CC(=O)Oc1ccccc1C(=O)O" \
  --noise-scale 0.5 --num-samples 32 \
  --output "$OUTPUT_DIR/aspirin_analogues.csv"

# 3. Property-conditioned CVAE generation (works with both .ckpt and .delta.pt)
python examples/generate_conditional.py \
  --checkpoint "$CKPT_SA_SCORE" \
  --vocab "$VOCAB_FILE" \
  --target-label 0.25 --prior-mode conditional \
  --num-samples 32 \
  --output "$OUTPUT_DIR/sa_score_025.csv"

# 4. Packaged CLI entry point (Click group requires the `cli` subcommand)
star-vae-generate cli \
  --ckpt-path "$PRETRAINED_VAE_CKPT" \
  --vocab-file "$VOCAB_FILE" \
  --num-samples 32 --unconstrained \
  --output-csv "$OUTPUT_DIR/random_cli.csv"
```

After installing checkpoints, run checkpoint-backed compatibility smoke tests
with `pytest -m requires_ckpt`.

## Documentation

- [examples/README.md](examples/README.md) — Standalone generation script modes,
  options, label conventions, and output CSV schema.
- [docs/checkpoints_and_results.md](docs/checkpoints_and_results.md) — Complete
  v1.1.0 checkpoint & results inventory, route/schedule slugs, `.delta.pt`
  export, canonical layouts, maintainer build commands, and verification record.
- [docs/experiments.md](docs/experiments.md) — Supported command boundary,
  dataset preparation, training, MOSES/Tartarus/CFG/ablation workflows, and
  reproducibility limits.

## Citation

```bibtex
@article{kwon2026starvae,
  title   = {{STAR-VAE}: A Scalable Latent-Variable Transformer for Controllable Molecular Generation},
  author  = {Bum Chul Kwon and Ben Shapira and Moshiko Raboh and Shreyans Sethi and Shruti Murarka and Joseph A. Morrone and Leili Zhang and Wendy Cornell and Pablo Meyer and Jianying Hu and Parthasarathy Suryanarayanan},
  journal = {arXiv preprint arXiv:2511.02769},
  year    = {2026},
  url     = {https://arxiv.org/abs/2511.02769}
}
```

See [CITATION.cff](CITATION.cff) for the machine-readable citation.

## Community and License

- Issues & support: [.github/SUPPORT.md](.github/SUPPORT.md)
- Contributing guidelines: [.github/CONTRIBUTING.md](.github/CONTRIBUTING.md)
- Security & checkpoint trust policy: [.github/SECURITY.md](.github/SECURITY.md)

STAR-VAE and its released model weights are provided under the
[OpenMDW License Agreement 1.0](LICENSE). Datasets are not redistributed and
remain under their providers' terms. The bundled RDKit SA-score fragment
resource `bmfm_sm_gen/utils/fpscores.pkl.gz` (SHA-256
`10dcef9340c873e7b987924461b0af5365eb8dd96be607203debe8ddf80c1e73`) is
distributed with the attribution in `bmfm_sm_gen/utils/sascorer.py`.
