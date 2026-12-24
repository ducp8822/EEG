# MAET graph encoder study — within fold-seed

Date: 2026-09-23  
Protocol: `within`, five folds (`s01/f1–f4`, `s02/f1`), fold-specific seeds, same training configuration as the MAET encoder study.

## What was tested

`MAETGraphEncoder` replaces MAET's EEG tokenizer with a graph stack over the 62 EEG electrodes. The graph connects electrodes within each canonical scalp region and adjacent channel indices, because the current feature store does not include electrode coordinates.

- GCN: residual graph convolution + node FFN, then five band-conditioned graph readout tokens.
- GAT: multi-head additive graph attention on the same fixed support, then the same readout.
- Residual variants: original MAET full-input EEG tokens are preserved and fused with the GCN/GAT tokens before the unchanged MAET blocks, modality fusion, and head.

## Results

| Encoder | Params | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| MAET original | — | — | 0.6273 | **0.5483** |
| MAET + regional-spectral encoder | 144,053 | 0.8180 | 0.6241 | **0.5639** |
| MAET + pure GCN graph tokenizer | 109,924 | 0.6678 | 0.2959 | 0.2767 |
| MAET + pure GAT graph tokenizer | 100,612 | 0.6979 | 0.3680 | 0.3221 |
| MAET + residual GCN view | 174,116 | 0.7632 | 0.5630 | 0.4874 |
| MAET + residual GAT view | 164,804 | 0.7740 | 0.5585 | 0.4756 |
| MAET + residual GAT + regional-spectral | 167,302 | 0.7673 | 0.5513 | 0.4571 |

The graph branches are useful on some folds (for example, residual GCN reaches 0.7062 on `s01/f1`), but the gains are not stable across folds and do not beat either MAET baseline. The main likely limitation is the proxy topology: channel-order adjacency is not a reliable physical electrode graph, and the 62-node message passing can oversmooth subject-specific signals.

## Artifacts

- Code: `eeg_pipeline/models/maet_graph_encoder.py`
- Residual code: `eeg_pipeline/models/maet_graph_augmented_encoder.py`
- Study runners: `run_maet_graph_study.py`, `run_maet_graph_augmented_study.py`
- Pure results: `outputs/eeg_architecture/seed_vii_graph_encoder_study/screening_20260923_090549/graph_encoder_summary.csv`
- Residual results: `outputs/eeg_architecture/seed_vii_graph_encoder_study/augmented_screening_20260923_092015/graph_augmented_summary.csv`

Next graph iteration should use real 10–20 electrode coordinates (or a learned sparse adjacency) and region-level graph nodes, rather than treating channel index as geometry.

## Regional-spectral improvement attempts

Two follow-up encoders were benchmarked without changing the MAET blocks:

| Variant | Macro-F1 |
|---|---:|
| Current full + regional-spectral | **0.5639** |
| Adaptive regional + region/band/token mixing | 0.4720 |
| Near-identity channel-attentive regional | 0.4863 |

The original regional-spectral branch remains the selected implementation. The experiments suggest that, under this protocol, extra learned pooling/mixing over the approximate region map is less robust than the simple mean + per-band gated projection. Experimental code and results:

- `eeg_pipeline/models/maet_adaptive_augmented_encoder.py`
- `outputs/eeg_architecture/seed_vii_regional_encoder_study/maet_adaptive_regional_20260923_095921/within_results.csv`
- `eeg_pipeline/models/maet_attentive_regional_encoder.py`
- `outputs/eeg_architecture/seed_vii_regional_encoder_study/maet_attentive_regional_20260923_100720/within_results.csv`

## Three-view follow-up

The follow-up keeps the original MAET token path as the identity path and adds two near-zero initialized residual gates: one for GAT tokens and one for regional-spectral tokens. It reaches macro-F1 `0.4571` (`s01/f1=0.6342`, `s01/f2=0.2981`, `s01/f3=0.4248`, `s01/f4=0.5801`, `s02/f1=0.3482`), so the extra branch is not yet a candidate to replace the `0.5639` regional-spectral model.

- Code: `eeg_pipeline/models/maet_residual_gat_region_encoder.py`
- Results: `outputs/eeg_architecture/seed_vii_graph_encoder_study/maet_residual_gat_region_20260923_094333/within_results.csv`

## Fusion study with the selected regional-spectral encoder

The EEG branch was held constant at the selected `MAETAugmentedEncoder` regional-spectral design. Only the modality fusion applied to the EEG and Eye CLS embeddings was changed. The control is the original scalar MAET fusion, which scores both modality vectors with one shared weight vector and applies a two-way softmax.

| Fusion | Params | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| Original scalar MAET fusion (control) | 144,053 | 0.8180 | 0.6241 | **0.5639** |
| Feature-wise vector-gated fusion | 148,501 | 0.7452 | 0.5227 | 0.4357 |
| Low-rank bilinear interaction fusion | 156,725 | **0.8296** | 0.5934 | 0.5523 |
| Eye-conditioned FiLM fusion | 148,469 | 0.7957 | 0.5095 | 0.4329 |
| Identity-preserving residual hybrid fusion | 154,646 | **0.8364** | 0.6023 | 0.5422 |
| Identity-preserving token cross-attention fusion | 154,710 | 0.7359 | 0.5950 | 0.4982 |

All five variants were run on the same five within fold-seeds. Bilinear fusion is the strongest direct replacement and improves accuracy, but its Macro-F1 remains `0.0116` below the scalar control. The identity-preserving residual variant has the best accuracy, but still loses `0.0217` Macro-F1. The token cross-attention branch is unstable on `s02/f1` and falls to `0.4982` Macro-F1 overall. The vector gate and FiLM variants also overfit the modality interaction on this small fold protocol. The original scalar fusion therefore remains the champion; future fusion work should add stronger regularization or modality dropout before increasing interaction capacity.

- Shared fusion modules: `eeg_pipeline/models/maet_fusion_variants.py`
- Runner: `run_maet_fusion_study.py`
- Gated results: `outputs/eeg_architecture/seed_vii_fusion_study/gated_fusion_20260923_104844/within_results.csv`
- Bilinear results: `outputs/eeg_architecture/seed_vii_fusion_study/bilinear_fusion_20260923_105452/within_results.csv`
- FiLM results: `outputs/eeg_architecture/seed_vii_fusion_study/film_fusion_20260923_110049/within_results.csv`
- Residual hybrid results: `outputs/eeg_architecture/seed_vii_fusion_study/residual_fusion_20260923_110752/within_results.csv`
- Token cross-attention results: `outputs/eeg_architecture/seed_vii_fusion_study/token_cross_fusion_20260923_112554/within_results.csv`

## Learnable region assignment follow-up

The next low-risk variant keeps the original six-region prior and gated per-band regional tokenizer, but makes the channel-to-region assignment soft and learnable. The assignment starts from the existing region map and can adjust during training; the original full MAET EEG path and all MAET blocks remain unchanged.

| Encoder | Params | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| MAET + regional-spectral (fixed map) | 144,053 | 0.8180 | 0.6241 | **0.5639** |
| MAET + learnable soft region assignment | 144,425 | 0.8169 | 0.6204 | 0.5621 |

The learnable map is effectively tied with the fixed map but is slightly lower by `0.0018` Macro-F1 on the same five fold-seed protocol, so it is not promoted as the new champion. This also suggests that the current region prior is already a useful regularizer; unconstrained assignment is not enough to improve it. The next meaningful step would be to initialize the prior from true electrode coordinates or constrain the learned map with spatial smoothness/entropy regularization.

- Code: `eeg_pipeline/models/maet_learnable_region_encoder.py`
- Runner: `run_maet_learnable_region.py`
- Results: `outputs/eeg_architecture/seed_vii_regional_encoder_study/maet_learnable_region_20260923_102222/within_results.csv`

## Architecture-owned objective study

The selected fixed-map regional-spectral encoder and original scalar MAET fusion were held constant. The model now owns its optional training objective through `build_loss(cfg)`, while the shared trainer continues to provide the default weighted classification loss for architectures that do not define one. Three auxiliary-objective variants were evaluated on the same five within fold-seeds.

| Objective | Params | Accuracy | Balanced accuracy | Macro-F1 | Delta vs regional-spectral control |
|---|---:|---:|---:|---:|---:|
| Classification only (previous control) | 144,053 | 0.8180 | 0.6241 | 0.5639 | - |
| Modality auxiliary classification | 145,206 | 0.8448 | 0.6505 | 0.6111 | +0.0472 |
| Intensity regression (Smooth L1) | 145,206 | **0.8585** | **0.6791** | **0.6368** | **+0.0729** |
| Joint intensity + modality auxiliary | 145,206 | 0.8532 | 0.6628 | 0.6315 | +0.0676 |

Intensity-only is the new five-fold champion. It improves Macro-F1 by `0.0729` absolute over the previous regional-spectral model and by `0.0884` over original MAET (`0.5483`). Modality auxiliary classification also helps, but adding it to intensity regression reduces Macro-F1 by `0.0053`; therefore the joint objective is not promoted. The relatively high fold standard deviation (`0.2036` for the intensity variant) means this result should next be confirmed on the complete within-subject protocol rather than treated as a final generalization estimate.

- Canonical model and loss: `eeg_pipeline/models/maet_multitask_encoder.py`
- Dynamic loss integration: `eeg_pipeline/models/__init__.py`, `eeg_pipeline/phase2_train.py`
- Runner: `run_maet_objective_study.py`
- Intensity results: `outputs/eeg_architecture/seed_vii_objective_study/maet_intensity_20260923_115110/within_results.csv`
- Modality auxiliary results: `outputs/eeg_architecture/seed_vii_objective_study/maet_modality_aux_20260923_115721/within_results.csv`
- Joint results: `outputs/eeg_architecture/seed_vii_objective_study/maet_joint_20260923_120329/within_results.csv`
