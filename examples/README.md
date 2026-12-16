# Generation Examples

These standalone scripts load STAR-VAE Lightning checkpoints (`.ckpt` and
base-referenced `.delta.pt`) without training configs. Run them from the
repository root after `source .env` and installing the checkpoint archive (see
[README.md](../README.md#checkpoints-and-experimental-results) and
[docs/checkpoints_and_results.md](../docs/checkpoints_and_results.md)).

PyTorch checkpoint loading is unsafe for untrusted files. Only use checkpoints
from a trusted source. The examples are CI-checked public interfaces; see
[docs/experiments.md](../docs/experiments.md#supported-command-boundary) for
the supported command boundary.

## VAE: Random Prior

Omitting `--input-smiles` samples $z \sim \mathcal{N}(0, I)$ and decodes it.
This is random-prior generation, not seed-guided generation.

```bash
python examples/generate_unconditional.py \
  --checkpoint "$PRETRAINED_VAE_CKPT" \
  --vocab "$VOCAB_FILE" \
  --num-samples 32 \
  --temperature 1.0 \
  --seed 42 \
  --output "$OUTPUT_DIR/random.csv"
```

## VAE: Seed-Guided

With `--input-smiles`, the script encodes the molecule to its latent mean and
adds isotropic Gaussian noise scaled by `--noise-scale`. Similarity is an
intended tendency, not a guarantee.

```bash
python examples/generate_unconditional.py \
  --checkpoint "$PRETRAINED_VAE_CKPT" \
  --vocab "$VOCAB_FILE" \
  --input-smiles "CC(=O)Oc1ccccc1C(=O)O" \
  --noise-scale 0.5 \
  --num-samples 32 \
  --output "$OUTPUT_DIR/aspirin_analogues.csv"
```

Inspect all options with `python examples/generate_unconditional.py --help`.
Defaults: `--checkpoint $PRETRAINED_VAE_CKPT`, `--vocab $VOCAB_FILE`,
`--noise-scale 0.3`, `--num-samples 32`, `--temperature 1.0`, `--seed 42`,
`--top-k` off, `--device` auto-selects CUDA when available.

## CVAE: Property-Conditioned Prior

Without `--input-smiles`, `generate_conditional.py` samples the selected latent
prior and conditions decoding on `--target-label`:

- `--prior-mode auto`: use $p_\theta(z \mid y)$ if enabled by the checkpoint, else $\mathcal{N}(0, I)$.
- `--prior-mode conditional`: require and use $p_\theta(z \mid y)$.
- `--prior-mode standard`: force $\mathcal{N}(0, I)$ while retaining decoder label conditioning.

```bash
python examples/generate_conditional.py \
  --checkpoint "$CKPT_SA_SCORE" \
  --vocab "$VOCAB_FILE" \
  --target-label 0.25 \
  --prior-mode conditional \
  --num-samples 32 \
  --output "$OUTPUT_DIR/sa_score_025.csv"
```

`generate_conditional.py` accepts labels only in `[0, 1]`. Label semantics come
from the checkpoint's training data and must not be transferred across
checkpoints:

- For `cvae_sa_score` and controlled-study SA models, larger normalized values
  represent larger SA scores.
- For stratified Tartarus checkpoints produced by the current ranking function,
  labels are ascending percentile ranks of docking score: `0` is the strongest
  end (most negative score) and `1` is the weakest end (approaching zero).

## CVAE: Seed-Guided + Property-Conditioned

Perturbs the encoded seed and conditions the decoder on `--target-label`
(does not sample the learned conditional prior):

```bash
python examples/generate_conditional.py \
  --checkpoint "$CKPT_SA_SCORE" \
  --vocab "$VOCAB_FILE" \
  --input-smiles "CC(=O)Oc1ccccc1C(=O)O" \
  --target-label 0.25 \
  --noise-scale 0.4 \
  --num-samples 32 \
  --output "$OUTPUT_DIR/aspirin_sa_analogues.csv"
```

Inspect all options with `python examples/generate_conditional.py --help`.
Default checkpoint is `$CKPT_SA_SCORE`; `--target-label` is required.

## CFG and Attempt-Level Output Schema

Neither standalone example applies classifier-free guidance; paper-specific CFG
implementations live in `bmfm_sm_gen/scripts/exp17c_*_generate.py` (see
[docs/experiments.md](../docs/experiments.md#specialized-cfg-scripts)).

Both standalone examples preserve one row per requested attempt (a failed decode
has an empty `smiles` cell). Downstream scoring or docking can reduce the
usable denominator, so report attempted, valid decoded, scored, and
successfully docked counts separately.
