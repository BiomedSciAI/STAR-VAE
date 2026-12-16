# Checkpoints, Experimental Results, and Verification

This guide is the authoritative reference for the two curated STAR-VAE v1.1.0
release archives:

1. **Model checkpoints:** `star_vae_checkpoints_v1.1.0.zip` (**212 trained
   STAR-VAE models + 6 vocabulary/mask JSONs = 218 files**; 8.05 GB compressed /
   8.84 GB uncompressed; SHA-256
   `599b77e865ca6d4e9f69aa2b279d334b114fc4f3a80093c20264714fde74fda9`)
2. **Curated experimental results:** `star_vae_paper_results_v1.1.0.zip`
   (**925 curated files**; 10.82 MB compressed / 49.14 MB uncompressed; SHA-256
   `05cc52a5421b66ba9010dba1b2c90bcb6a369cf430cc910420676dac6eab3e78`)

The checkpoint archive accompanies STAR-VAE as Model Materials under the
repository's [OpenMDW License Agreement 1.0](../LICENSE). Both archives exclude
third-party datasets, third-party baseline weights/environments, raw
generated-molecule CSV dumps, and the four scikit-learn Measured-Activity QSAR
surrogate evaluators (`*_final_model.joblib`).

Authoritative release metadata (`checkpoint_bundle.json`, `checkpoints.sha256`,
`paper_results_bundle.json`, `paper_results.sha256`) is committed directly in
this repository so verification remains independent of the archive host.

---

## Model Scope (v1.1.0)

1. **Canonical v1.0.0 models (20 full sanitized `.ckpt`, backward-compatible paths):**
   - `vae_pubchem80m/last.ckpt` (**STAR-VAE-PubChem**): 89.18M-parameter PubChem
     SELFIES pretrained VAE backbone (random-prior and seed-guided generation;
     also serves as the frozen backbone for all 168 controlled-study `.delta.pt`
     models).
   - `vae_moses/last.ckpt` (**STAR-VAE-MOSES**): historical 7.7M-parameter
     MOSES comparison VAE (uses the 328-token PubChem SELFIES vocabulary;
     `vae_moses/smiles_vocab_moses.json` is a separate 28-token historical
     SMILES asset and must not be supplied to `vae_moses`).
   - `cvae_sa_score`, `cvae_b3db`, `cvae_{1syh,4lde,6y2f}`,
     `cvae_{1syh,4lde,6y2f}_stratified`: historical property-conditioned CVAEs
     (including the historical SA-score CVAE and stratified percentile-rank
     Tartarus docking CVAEs, where `0` is the strongest/more-negative end and
     `1` is the weakest/less-negative end).
   - `ablations/<10 verified variants>/last.ckpt`: historical configuration
     study checkpoints (**SA-Ref** and verified variants across Tokenization,
     Bottleneck, Cond. scope, Adaptation, and KL schedule; Table S7). The
     PubChem SMILES-tokenization checkpoint
     (`ablations/a1_smiles_tokenization/last.ckpt`) remains intentionally
     omitted because its exact 231-token PubChem SMILES vocabulary is
     unavailable.
2. **Representation Study models (24 full sanitized `.ckpt` + 4 vocab/mask JSONs):**
   - `controlled_studies/representation/moses_pretrain/{selfies,smiles}_seed{7,13,42}/{selected,final}.ckpt`:
     12 matched MOSES pretraining checkpoints (**STAR-VAE-Small-SELFIES** and
     **STAR-VAE-Small-SMILES**, `MaskedVAELightningModule`; Tables 2 & S4).
   - `controlled_studies/representation/sa_adapted/{selfies,smiles}_seed{7,13,42}/{selected,final}.ckpt`:
     12 matched SA-adapted checkpoints (**STAR-VAE-Small-SELFIES** and
     **STAR-VAE-Small-SMILES**, `MaskedCVAELightningModule`; Tables 5 & S15).
   - `controlled_studies/vocabs/`: 29-token `moses_vocab_{selfies,smiles}.json`
     and `moses_active_tokens_{selfies,smiles}.json`.
3. **Controlled-study multi-seed models (168 base-referenced `.delta.pt` checkpoints):**
   - **Conditioning Factorial** (48 models; Table 5, Figs. 2 & 4, Tables S9 & S11):
     `controlled_studies/sa_conditioning/{no_label,film_only,post_only,post_film,prior_only,prior_film,prior_post,full}_seed{7,13,42}/{selected,final}.delta.pt`
   - **Encoder-Pooling Sensitivity** (24 models; Table S10):
     `controlled_studies/sa_pooling_sensitivity/{all_positions,nonpadding}_{post_film,full}_seed{7,13,42}/{selected,final}.delta.pt`
   - **Adaptation-Schedule Study** (24 models; Tables 7 & S12):
     `controlled_studies/sa_schedules/{joint,staged_freeze,cond_only,staged_joint}_seed{7,13,42}/{selected,final}.delta.pt`
   - **Measured-Activity Study — Unified NVIDIA A30 `bf16-mixed` Cohort** (72 models; Tables 8 & S14):
     `controlled_studies/chembl_bioactivity/{ABL1,BRD4,GRL,hiv1protease}_{full,nolabel,shuffled}_seed{7,13,42}/{selected,final}.delta.pt`

---

## Manuscript-to-Checkpoint Crosswalk

Canonical v1.0.0 models keep their original paths for backward compatibility,
while all controlled-study models use human-readable directory names that match
the per-run provenance directories in `star_vae_paper_results_v1.1.0.zip` 1-to-1.
Every entry in [`checkpoint_bundle.json`](../checkpoint_bundle.json) carries
`paper_name`, `paper_study`, and `paper_role` metadata.

### Conditioning Factorial Routes (`controlled_studies/sa_conditioning/<route>_seed{7,13,42}/`)

| Manuscript Route Name | Directory Slug | Source Code (in CSVs) | Active Conditioning Pathways |
|---|---|---|---|
| **No-label** | `no_label` | `p0q0d0` | None ($\mathcal{N}(0,I)$ prior) |
| **FiLM-only** | `film_only` | `p0q0d1` | Decoder FiLM |
| **Post-only** | `post_only` | `p0q1d0` | Posterior label projection |
| **Post+FiLM** | `post_film` | `p0q1d1` | Posterior label projection + Decoder FiLM |
| **Prior-only** | `prior_only` | `p1q0d0` | Learned conditional prior $p_\theta(z\mid y)$ |
| **Prior+FiLM** | `prior_film` | `p1q0d1` | Learned conditional prior + Decoder FiLM |
| **Prior+Post** | `prior_post` | `p1q1d0` | Learned conditional prior + Posterior label projection |
| **Full** | `full` | `p1q1d1` | Prior + Post + FiLM |

### Encoder-Pooling Sensitivity (`controlled_studies/sa_pooling_sensitivity/<pool>_<route>_seed{7,13,42}/`)

| Manuscript Condition | Directory Slug | Source Code (in CSVs) |
|---|---|---|
| **All-position mean pooling** (Post+FiLM / Full) | `all_positions_{post_film,full}` | `plain/{p0q1d1,p1q1d1}` |
| **Nonpadding mean pooling** (Post+FiLM / Full) | `nonpadding_{post_film,full}` | `masked/{p0q1d1,p1q1d1}` |

### Adaptation-Schedule Study Policies (`controlled_studies/sa_schedules/<schedule>_seed{7,13,42}/`)

| Manuscript Schedule Name | Directory Slug | Source Code (in CSVs) | Phase 1 (Epochs 1–10) | Phase 2 (Epochs 11–20) |
|---|---|---|---|---|
| **Joint** | `joint` | `arm_a` | LoRA + Conditioning | LoRA + Conditioning |
| **Staged-Freeze** | `staged_freeze` | `arm_b` | LoRA + FiLM/proj. (Prior/Post frozen) | Conditioning only (LoRA frozen) |
| **Cond-Only** | `cond_only` | `arm_c` | Conditioning only (no LoRA) | Conditioning only (no LoRA) |
| **Staged-Joint** | `staged_joint` | `arm_d` | Reuses Staged-Freeze Phase 1 | LoRA + Conditioning (joint) |

### Measured-Activity Study & Historical Configuration Checkpoints

| Manuscript Name | On-Disk Path |
|---|---|
| **Measured-Activity (Unified A30): Full / No-label / Shuffled-label** | `controlled_studies/chembl_bioactivity/{ABL1,BRD4,GRL,hiv1protease}_{full,nolabel,shuffled}_seed{7,13,42}/{selected,final}.delta.pt` (`Backbone` uses `vae_pubchem80m/last.ckpt`) |
| **SA-Ref** | `ablations/ref_selfies_pubchem/last.ckpt` |
| **Tokenization** (SELFIES supp.) | `ablations/a1_selfies_tokenization_supp/last.ckpt` |
| **Bottleneck** (Deterministic AE) | `ablations/a2_deterministic_ae/last.ckpt` |
| **Cond. scope** (No cond. / Enc. only / Dec. only) | `ablations/a3_{no,encoder,decoder}_conditioning/last.ckpt` |
| **Adaptation** (Frozen backbone / Full fine-tuning) | `ablations/a4_{frozen_backbone,full_finetune}/last.ckpt` |
| **KL schedule** (Linear $\beta$ / Fixed $\beta$) | `ablations/a5_{linear_annealing,fixed_beta}/last.ckpt` |

---

## Delta Checkpoints (`.delta.pt`) and Standalone Export

Every Conditioning Factorial, Encoder-Pooling Sensitivity, Adaptation-Schedule
Study, and Measured-Activity Study model was fine-tuned with LoRA + conditioning
modules on top of the frozen `STAR-VAE-PubChem` (`vae_pubchem80m/last.ckpt`)
backbone, so ~97.5% (~356 MB) of each checkpoint's tensors are bit-for-bit
identical to `vae_pubchem80m/last.ckpt`. Storing only the ~8–9 MB
modified/added tensors in `.delta.pt` reduces the 168 multi-seed checkpoints from
~63 GB to ~1.4 GB while recording cryptographic SHA-256 digests of both the base
checkpoint file and the reconstructed full `state_dict`.

- **Direct loading (no manual step required):**
  `CVAELightningModule.load_from_checkpoint(...)` automatically detects
  `.delta.pt` files, locates `vae_pubchem80m/last.ckpt`, verifies both SHA-256
  digests, merges tensors in memory, and returns the exact full model.
  `examples/generate_conditional.py` and `star-vae-generate` accept `.delta.pt`
  paths directly.
- **Optional standalone `.ckpt` export:**
  If an external script needs a self-contained `.ckpt` file on disk, pass
  `--materialize-deltas` to `scripts/install_checkpoints.sh` or run
  `scripts/materialize_delta_checkpoint.py`:

```bash
# List all 168 delta checkpoints
python scripts/materialize_delta_checkpoint.py --list

# Export a single delta checkpoint (Conditioning Factorial Full route, seed 7)
python scripts/materialize_delta_checkpoint.py \
  --delta checkpoints/controlled_studies/sa_conditioning/full_seed7/selected.delta.pt \
  --output /path/to/selected.ckpt

# Export an entire study (--select sa_conditioning|c1, sa_pooling_sensitivity|c1_pooling,
# sa_schedules|c2, chembl_bioactivity|c3, or all)
python scripts/materialize_delta_checkpoint.py \
  --checkpoint-dir checkpoints \
  --select sa_conditioning
```

---

## Canonical Directory Layouts

### Checkpoints (`checkpoints/`)

```text
checkpoints/
  vae_pubchem80m/{last.ckpt,vocab.json}
  vae_moses/{last.ckpt,smiles_vocab_moses.json}
  cvae_sa_score/last.ckpt
  cvae_b3db/last.ckpt
  cvae_{1syh,4lde,6y2f}/last.ckpt
  cvae_{1syh,4lde,6y2f}_stratified/last.ckpt
  ablations/<10 verified v1.0.0 variants>/last.ckpt
  controlled_studies/
    vocabs/
      moses_vocab_{selfies,smiles}.json
      moses_active_tokens_{selfies,smiles}.json
    representation/
      moses_pretrain/{selfies,smiles}_seed{7,13,42}/{selected,final}.ckpt
      sa_adapted/{selfies,smiles}_seed{7,13,42}/{selected,final}.ckpt
    sa_conditioning/{no_label,film_only,post_only,post_film,prior_only,prior_film,prior_post,full}_seed{7,13,42}/{selected,final}.delta.pt
    sa_pooling_sensitivity/{all_positions,nonpadding}_{post_film,full}_seed{7,13,42}/{selected,final}.delta.pt
    sa_schedules/{joint,staged_freeze,cond_only,staged_joint}_seed{7,13,42}/{selected,final}.delta.pt
    chembl_bioactivity/{ABL1,BRD4,GRL,hiv1protease}_{full,nolabel,shuffled}_seed{7,13,42}/{selected,final}.delta.pt
```

### Curated Experimental Results (`paper_results/controlled_studies/`)

```text
paper_results/controlled_studies/
  START_HERE.md                      # Narrative navigation guide
  DISPLAY_CROSSWALK.csv              # 24-row manuscript display -> results & checkpoints map
  README.md
  REPRODUCIBILITY_MANIFEST.{csv,md}
  00_environment_and_splits/         # Environment snapshot, scalers, split definitions
  01_unconditional_and_seed_guided/  # Standardized 72-pos reruns, overlap, rediscovery, public baselines, MOSES pretraining
  02_sa_conditioning_and_schedules/  # Conditioning factorial, pooling/guidance sensitivity, adaptation schedules, SA representation
  03_chembl_bioactivity/             # Unified A30 cohort, shuffled controls, 314-row SI candidates, QSAR evaluator metrics
  04_docking_and_rescoring/          # Tartarus QVina & smina rescoring summaries
  05_audits_and_reconciliation/      # Historical SA reconciliation, MolGPT stereo diagnostic, SA forensics, audit receipts
```

Both installers create these layouts automatically, reject path traversal and
symlink entries, refuse to overwrite non-empty destinations, and verify every
extracted file's SHA-256 against the repository manifests. Use
`--accept-unverified-integrity` only for a deliberately different trusted
archive.

---

## Installation & Maintainer Build

### Download and install

Place the downloaded ZIPs in the repository root (see
[README.md](../README.md#checkpoints-and-experimental-results) for download
locations) and run:

```bash
# Checkpoints (optionally pass --materialize-deltas sa_conditioning|all)
bash scripts/install_checkpoints.sh

# Experimental results
bash scripts/install_paper_results.sh
```

Pass `--zip /path/to/archive.zip` and/or `--dir /path/to/dest` to customize
paths. Archives are retained after extraction. A source checkout and archive
from different release versions may not verify together; use matching tags.

### Maintainer rebuild

```bash
# Rebuild checkpoint archive from local sources
python scripts/build_checkpoint_archive.py \
  --source checkpoints \
  --studies-source /path/to/controlled_studies_runs \
  --manifest checkpoint_bundle.json \
  --output star_vae_checkpoints_v1.1.0.zip \
  --checksums checkpoints.sha256 \
  --force

# Or rebuild deterministically from an already-extracted v1.1.0 checkpoints/ directory
python scripts/build_checkpoint_archive.py \
  --source /path/to/extracted/checkpoints \
  --output star_vae_checkpoints_v1.1.0.zip \
  --checksums checkpoints.sha256
```

The checkpoint builder strips callbacks, optimizer/scheduler state, logger state,
training-loop state, and local filesystem paths, retaining only model tensors,
portable architecture hyperparameters, basic epoch/step provenance, and a
vocabulary SHA-256.

Several v1.0.0 weights are historical `last.ckpt` artifacts. Consult the
provenance fields and caveats in `checkpoint_bundle.json` (`null` config or
`UNKNOWN` training seed means the released artifacts do not establish the value)
before making an exact-reproduction claim.

**Trust warning:** PyTorch `.ckpt` and `.delta.pt` files can contain pickle
data. Only load checkpoints obtained from a trusted source. See
[SECURITY.md](../.github/SECURITY.md).

---

## Release Verification Record (v1.1.0)

Verification date: 2026-12-12  
Environment: Linux x86-64, CPython 3.11.13, PyTorch 2.1.0, CPU-only verification

### Archive & sanitization checks

- ZIP CRC integrity passed on both `star_vae_checkpoints_v1.1.0.zip` and
  `star_vae_paper_results_v1.1.0.zip`.
- Archive membership exactly matched `checkpoint_bundle.json` (218 files) and
  `paper_results_bundle.json` (925 files).
- Both installers (`scripts/install_checkpoints.sh` and
  `scripts/install_paper_results.sh`) verified archive SHA-256 digests and every
  individual extracted-file SHA-256 digest in isolated temporary directories.
- Excluded assets — `ablations/a1_smiles_tokenization/last.ckpt`, scikit-learn
  QSAR `*_final_model.joblib` evaluators, third-party datasets/weights/environments,
  and raw generated-molecule CSV dumps — are absent.
- Recursive scans of all non-tensor metadata across all 212 checkpoints and all
  925 extracted result files confirmed **zero** personal/internal filesystem
  paths, usernames, cluster hostnames, or legacy repository names.
- All 96 controlled-study run provenance directories in the results archive
  match the human-readable checkpoint directory layout 1-to-1, and all 24
  display rows in `DISPLAY_CROSSWALK.csv` resolve to archived files.

### Model loadability & delta round-trip checks

Every one of the **212 models** in the extracted `star_vae_checkpoints_v1.1.0.zip`
archive was loaded on CPU via its declared Lightning module
(`VAELightningModule`, `CVAELightningModule`, `MaskedVAELightningModule`, or
`MaskedCVAELightningModule`):

- **44/44 full `.ckpt` models** (20 canonical v1.0.0 + 24 Representation Study)
  loaded cleanly with exact vocabulary sizes (328 tokens for PubChem SELFIES
  models, 29 tokens for matched MOSES Representation Study models).
- **168/168 `.delta.pt` models** (Conditioning Factorial, Encoder-Pooling
  Sensitivity, Adaptation-Schedule Study, and Unified A30 ChEMBL Bioactivity
  including all 24 shuffled-label controls) loaded directly via
  `CVAELightningModule.load_from_checkpoint(...)`, verifying both the base
  checkpoint SHA-256 and the exact reconstructed full `state_dict` SHA-256 on
  every load.
- Standalone `.delta.pt` → `.ckpt` materialization
  (`scripts/materialize_delta_checkpoint.py`) was verified on renamed
  checkpoints (including
  `sa_pooling_sensitivity/nonpadding_full_seed7/selected.delta.pt` and
  `chembl_bioactivity/GRL_shuffled_seed42/selected.delta.pt`) with exact
  reconstructed `state_dict` SHA-256 equality.

### Re-running verification tests

```bash
# Install and verify archives into temporary directories
bash scripts/install_checkpoints.sh \
  --zip star_vae_checkpoints_v1.1.0.zip \
  --dir /tmp/star-vae-checkpoints

bash scripts/install_paper_results.sh \
  --zip star_vae_paper_results_v1.1.0.zip \
  --dir /tmp/star-vae-results

# Run synthetic archive, delta-checkpoint, and bundle-load tests
pytest tests/test_checkpoint_archive.py tests/test_delta_checkpoint.py -v

PRETRAINED_VAE_CKPT=/tmp/star-vae-checkpoints/vae_pubchem80m/last.ckpt \
VOCAB_FILE=/tmp/star-vae-checkpoints/vae_pubchem80m/vocab.json \
pytest tests/test_generation.py::test_distributed_checkpoint_bundle_loads_expected_models \
  -m requires_ckpt -v
```

These checks establish archive integrity, sanitization, loader/tokenizer
compatibility, and exact delta reconstruction across all 212 models. They do
not reproduce paper-scale benchmark quality metrics or recover unknown
historical v1.0.0 training seeds.
