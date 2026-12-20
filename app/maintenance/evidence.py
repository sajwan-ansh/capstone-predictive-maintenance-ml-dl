"""Read-only access to archived benchmark and research tables."""
from functools import lru_cache

import pandas as pd

from .settings import FD_RESULTS, IMS_RESULTS, IMS_BATCH

VALIDATION = "experiments_FD004/results/batch2_validation_comparison.csv"
OFFICIAL = f"{FD_RESULTS}/official_benchmark_comparison.csv"
FD_TERMINAL = f"{FD_RESULTS}/official_terminal_predictions.csv"
FD_ATTRIBUTION = f"{FD_RESULTS}/sensor_importance_vs_vulnerability.csv"
IMS_ATTRIBUTION = f"{IMS_BATCH}/feature_importance_by_fold.csv"
IMS_OMISSION = f"{IMS_BATCH}/single_feature_vulnerability.csv"
CROSS = f"{IMS_BATCH}/cross_dataset_comparison.csv"

TABLES = (
    VALIDATION, OFFICIAL, FD_TERMINAL, FD_ATTRIBUTION, IMS_ATTRIBUTION, IMS_OMISSION, CROSS,
    *(f"{FD_RESULTS}/{name}.csv" for name in (
        "sensor_noise_summary", "missing_sensor_summary", "limited_history_performance",
        "extreme_errors_top10", "paired_bootstrap_model_differences",
    )),
    *(f"{IMS_RESULTS}/{name}.csv" for name in (
        "fold_metrics", "pooled_metrics", "experiment_balanced_metrics", "seed_metrics", "efficiency",
    )),
    *(f"{IMS_BATCH}/{name}.csv" for name in (
        "robustness_balanced", "robustness_per_fold_and_bearing", "extreme_overestimation",
        "importance_rank_agreement", "training_seed_stability",
    )),
)


@lru_cache(maxsize=48)
def table(root, relative):
    return pd.read_csv(root / relative, float_precision="round_trip")
