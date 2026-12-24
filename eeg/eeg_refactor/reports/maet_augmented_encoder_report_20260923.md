# MAET Augmented Encoder report

## Protocol

- Split: `within`
- Folds: `within_s01_fold1..fold4`, `within_s02_fold1`
- Fold-specific seeds: `10043, 10044, 10045, 10046, 20043`
- Epochs and loss configuration are unchanged from the MAET reference.
- One MLflow parent run contains all five folds; no ensemble or post-processing is used.

## Architecture change

The MAET sequence blocks, modality fusion, and classifier are unchanged. Only the EEG encoder is replaced:

1. Keep the original full-input `MultiViewEmbedding` path (`[62, 5] -> [310] -> 5 tokens`).
2. Add a regional-spectral path: six fixed scalp regions produce one gated token per frequency band.
3. Concatenate the full-input and regional tokens and project back to the original MAET embedding dimension.
4. Feed those tokens into the original MAET blocks.

This is a single end-to-end MAET model with an improved encoder, not an ensemble.

## Results

| Model | Parameters | Macro-F1 | Accuracy | Balanced accuracy |
|---|---:|---:|---:|---:|
| MAET reference | 139,541 | 0.548322 | 0.785251 | 0.627327 |
| MAET augmented encoder | 144,053 | **0.563902** | **0.818025** | 0.624090 |

Improvement: **+0.015580 macro-F1** over the fold-seed MAET reference, and **+0.017231** over the original 0.5467 reference.

Per-fold macro-F1 (reference → augmented):

| Fold | Reference | Augmented | Δ |
|---|---:|---:|---:|
| s01/f1 | 0.654211 | 0.643768 | -0.010443 |
| s01/f2 | 0.469247 | 0.378758 | -0.090489 |
| s01/f3 | 0.853376 | 0.647057 | -0.206319 |
| s01/f4 | 0.329832 | 0.446353 | +0.116521 |
| s02/f1 | 0.434942 | 0.703574 | +0.268632 |

The mean clears the target, although fold variance remains high and should be addressed in follow-up work.

Artifacts:

- Code: `eeg_pipeline/models/maet_augmented_encoder.py`
- Results: `outputs/eeg_architecture/seed_vii_architecture_study/maet_augmented_encoder_foldseed_20260923/within_results.csv`
- Reference: `outputs/eeg_architecture/seed_vii_architecture_study/maet_foldseed_20260921/within_results.csv`
