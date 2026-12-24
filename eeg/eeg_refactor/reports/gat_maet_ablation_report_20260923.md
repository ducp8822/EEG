# GAT + MAET ablation — within fold-seed

Protocol: `within`, 5 folds (`s01/f1–f4`, `s02/f1`), fold-specific seeds, identical training configuration. Metric is mean segment macro-F1.

| Variant | Macro-F1 | Δ vs full |
|---|---:|---:|
| Full GAT + MAET + interaction fusion | 0.4232 | 0.0000 |
| MAET-only | 0.3175 | -0.1057 |
| GAT-only | 0.2635 | -0.1597 |
| Concat-only (remove product/abs-difference interaction) | 0.3000 | -0.1232 |

Interpretation:

- Adding the GAT branch to the MAET branch raises macro-F1 by **0.1057** relative to MAET-only in this joint architecture.
- Keeping MAET alongside the GAT branch is worth **0.1597** relative to GAT-only.
- The interaction features (`maet * gat` and `abs(maet - gat)`) contribute **0.1232** relative to concat-only; this is a controlled ablation effect, not an additive decomposition.

The full hybrid remains below the standalone MAET reference (0.5483), so it is not a winning backbone.

Artifacts:

- `outputs/eeg_architecture/seed_vii_architecture_study/gat_maet_ablation_full_20260923/within_results.csv`
- `outputs/eeg_architecture/seed_vii_architecture_study/gat_maet_ablation_maet_only_20260923/within_results.csv`
- `outputs/eeg_architecture/seed_vii_architecture_study/gat_maet_ablation_gat_only_20260923/within_results.csv`
- `outputs/eeg_architecture/seed_vii_architecture_study/gat_maet_ablation_concat_only_20260923/within_results.csv`
