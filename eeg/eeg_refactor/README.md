# SEED-VII EEG architecture pipeline

Refactor of the original monolithic `mlp.py` into three explicit phases while preserving the original SEED-VII data logic, z-score modes, within-subject / cross-subject protocols, intensity-weighted CE, checkpoint selection, and segment-level metrics.

## Structure

```text
eeg_refactor/
├── run.py
├── run_rit_objective_study.py  # compare RIT training objectives
├── requirements.txt
└── eeg_pipeline/
    ├── config.py
    ├── common.py
    ├── phase1_input.py        # load -> preprocess -> within/cross split -> DataLoader
    ├── phase2_train.py        # generic loss/optimizer/training loop
    ├── phase3_evaluate.py     # metrics/predictions/confusion matrix
    ├── tracking.py            # MLflow adapter
    ├── runner.py              # orchestration only
    ├── ablation.py            # RIT component ablations
    ├── cross_batch.py         # cross runs for completed full-within models
    └── models/
        ├── __init__.py        # loads models/<MODEL_NAME>.py
        ├── maet.py            # original MAET baseline
        └── rit.py             # RIT: MAET + regional-spectral view + intensity regression
```

## Data contract between phases

Phase 1 returns batches with:

```python
{
    "eeg": FloatTensor[B, 62, 5],   # electrode x frequency-band
    "eye": FloatTensor[B, 33],
    "label": LongTensor[B],
    "intensity": FloatTensor[B],
    "subject_id": LongTensor[B],
    "video_id": LongTensor[B],
    "fold_id": LongTensor[B],
    "segment_id": LongTensor[B],
}
```

A model only needs to implement:

```python
def forward(self, batch):
    eeg = batch["eeg"]   # [B, 62, 5]
    eye = batch["eye"]   # [B, 33]

    # Everything from here is an architecture decision:
    # flatten, CNN, GCN, Transformer, Mamba, EEG/Eye fusion, etc.
    ...

    return {"logits": logits}  # [B, 7]
```

Phase 1 never flattens the EEG exposed to the model. MAET flattens
`[B, 62, 5] -> [B, 310]` **inside `models/maet.py`** because flattening is part of
that architecture; RIT adds a regional view that keeps the electrode axis. Phase 2 and Phase 3 only depend on
`outputs["logits"]`, so they remain independent of the architecture.

## Run

From the directory containing `eeg_refactor/` and your repository `data/` folder:

```bash
pip install -r requirements.txt
python run.py --split-mode within --model rit
python run.py --split-mode cross --model rit
python run.py --split-mode within --model maet
```

Quick smoke run:

```bash
python run.py --split-mode within --max-folds 1 --epochs 2 \
    --study-type screening --screening-subset-name smoke
```

## Local output and PDF report

Every invocation creates a separate experiment directory grouped by architecture:

```text
output/
└── <architecture>/
    └── <experiment>/
        ├── experiment.json                 # split type and mean headline metrics
        ├── within_results.csv              # or cross_results.csv; one row per fold
        ├── within_results_summary.csv      # mean and standard deviation
        ├── subject_results.csv             # metrics recomputed per subject
        ├── subject_confusions/              # one confusion matrix per subject
        ├── overall_test_confusion.png
        ├── experiment_report.pdf           # subject/fold metrics and confusion matrices
        └── <fold_name>/                    # checkpoint and fold artifacts
```

Without `--experiment-name`, the local name is generated as
`<within|cross>_<timestamp>`. Reusing an explicit name also receives a timestamp
suffix when that directory already exists, so a completed experiment is not
overwritten.

If the package is not placed directly under the repository root, set:

```bash
export EEG_PROJECT_ROOT=/path/to/your/repository
```

## MLflow

Default tracking URI is already configured as:

```text
http://112.137.129.161:8836/
```

The canonical runner uses one stable MLflow Experiment per architecture and
protocol: `SEED_VII_<architecture>_<within|cross>`.

- `within`: each subject is a parent run (`subject_01`, ..., `subject_20`), with
  four real nested fold runs. Fold models, metrics, the architecture source file,
  and fold artifacts are logged on the child run. Mean/std metrics and the final
  PDF report are logged on the subject parent.
- `cross`: each held-out subject is one standalone run. Its model, architecture
  source, metrics, fold artifacts, and final PDF report are logged on that run.

Override from CLI:

```bash
python run.py --tracking-uri http://112.137.129.161:8836/
```

Disable temporarily:

```bash
python run.py --disable-mlflow
```

## RIT studies

Component ablations (`no_region`, `classification_only`) on the `within_s6_v1` subset:

```bash
python run.py --within-ablation-phase 1
```

Training objectives (`intensity`, `modality_aux`, `joint`) on five within folds:

```bash
python run_rit_objective_study.py --max-folds 5
```

## MLflow errors

By default, MLflow connection/logging errors emit a warning and do not kill training. Set `MLFLOW_FAIL_FAST=True` in `Config` if you want tracking failures to stop the experiment.

## Add a new architecture

1. Add `eeg_pipeline/models/my_model.py`.
2. Make its `forward(batch)` return at least `{"logits": logits}`.
3. Run with `--model my_model`; the file name is the model name.

Do not modify Phase 1 just because a model wants a different internal representation.
Start from `batch["eeg"]` with shape `[B, 62, 5]` and transform it inside your
model. Phase 2/3 stay unchanged as long as the output contains `logits`.
