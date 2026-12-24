"""Ablate auxiliary objectives on the RIT model."""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

from eeg_pipeline import Config
from eeg_pipeline.common import ensure_dir
from eeg_pipeline.runner import run_experiment


OBJECTIVES = {
    "intensity": {"RIT_INTENSITY_LOSS_WEIGHT": 0.10},
    "modality_aux": {"MAET_AUX_MODALITY_LOSS_WEIGHT": 0.10},
    "joint": {
        "RIT_INTENSITY_LOSS_WEIGHT": 0.10,
        "MAET_AUX_MODALITY_LOSS_WEIGHT": 0.10,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objectives", nargs="+", choices=tuple(OBJECTIVES), default=list(OBJECTIVES))
    parser.add_argument("--max-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--disable-mlflow", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    study_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    rows = []

    for objective in args.objectives:
        cfg = Config()
        cfg.MODEL_NAME = "rit"
        cfg.RIT_OBJECTIVE_KIND = objective
        cfg.SPLIT_MODE = "within"
        cfg.MAX_FOLDS = args.max_folds
        cfg.EPOCHS = args.epochs
        cfg.RUN_TAG = "rit_objective_study"
        cfg.EXPERIMENT_NAME = f"rit_{objective}_{study_id}"
        cfg.MLFLOW_EXPERIMENT_NAME = f"seed_vii_rit_{objective}"
        if args.batch_size is not None:
            cfg.BATCH_SIZE = args.batch_size
        if args.tracking_uri:
            cfg.MLFLOW_TRACKING_URI = args.tracking_uri
        if args.disable_mlflow:
            cfg.MLFLOW_ENABLED = False
        for key, value in OBJECTIVES[objective].items():
            setattr(cfg, key, value)

        result = run_experiment(cfg)
        result.insert(0, "objective", objective)
        rows.append(result)

    combined = pd.concat(rows, ignore_index=True)
    metric_cols = [
        column
        for column in (
            "test_segment_accuracy",
            "test_segment_balanced_accuracy",
            "test_segment_macro_f1",
        )
        if column in combined.columns
    ]
    summary = combined.groupby("objective", as_index=False)[metric_cols].agg(["mean", "std"])
    summary.columns = [
        "_".join(filter(None, column)).rstrip("_")
        for column in summary.columns.to_flat_index()
    ]
    output_dir = ensure_dir(
        Path(Config().OUTPUT_ROOT) / "rit_objective_study" / f"screening_{study_id}"
    )
    combined.to_csv(output_dir / "fold_results.csv", index=False)
    summary.to_csv(output_dir / "objective_summary.csv", index=False)
    print(f"Summary written to: {output_dir / 'objective_summary.csv'}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
