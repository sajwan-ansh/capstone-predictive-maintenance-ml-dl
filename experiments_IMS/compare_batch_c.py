"""Compute dimensionless and within-dataset FD004–IMS comparisons."""
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

from evaluate_ims import csv
from run_batch_c import RESULT
from train_ims import ROOT

FD = ROOT / "experiments_FD004/batch3/results"
IMS = ROOT / "experiments_IMS/results/outer"


def cross_dataset():
    fd = pd.read_csv(FD / "official_benchmark_comparison.csv").set_index("Model")
    terminal = pd.read_csv(FD / "official_terminal_predictions.csv")
    actual = terminal.Actual_RUL
    assert terminal.engine_id.nunique() == len(terminal) == 248
    for model, row in fd.iterrows():
        error = terminal[model] - actual
        nasa = np.where(error < 0, np.expm1(-error / 13), np.expm1(error / 10))
        np.testing.assert_allclose(
            [np.sqrt(np.mean(error**2)), np.abs(error).mean(), r2_score(actual, terminal[model]),
             nasa.sum(), error.mean(), 100 * error.gt(0).mean()],
            row[["RMSE", "MAE", "R2", "NASA_Score", "Bias", "Overestimation_Pct"]], rtol=1e-7, atol=1e-6)
    ims = pd.read_csv(IMS / "experiment_balanced_metrics.csv").set_index("method")
    noise = pd.read_csv(FD / "sensor_noise_summary.csv").query("Severity == 0.30").set_index("Model")
    missing = pd.read_csv(FD / "missing_sensor_summary.csv").query("Severity == 5").set_index("Model")
    history = pd.read_csv(FD / "limited_history_performance.csv")
    fd_rho = pd.read_csv(FD / "sensor_vulnerability_spearman.csv").set_index("Model")
    ims_rho = pd.read_csv(RESULT / "importance_rank_agreement.csv").query("comparison == 'shift_vs_zero_imputation'")
    robust = pd.read_csv(RESULT / "robustness_balanced.csv").query("training_seed == 42")
    fd_timing = pd.read_csv(ROOT / "experiments_FD004/results/batch2_validation_comparison.csv").set_index("Model")
    ims_timing = pd.read_csv(IMS / "efficiency.csv").query("seed == 42")
    rows = []
    for family, name in {"RF": "Random Forest", "XGB": "XGBoost", "LSTM": "LSTM", "GRU": "GRU"}.items():
        cap = history[(history.Model == name) & (history.Group == "At least 30 cycles")].set_index("History_Cap")
        robust_method = robust[robust.method.eq(family)]
        rho = ims_rho[ims_rho["first"].eq(family)].spearman_rho
        timing = ims_timing[ims_timing.method.eq(family)]
        get = lambda scenario, level: robust_method.loc[
            robust_method.scenario.eq(scenario) & robust_method.level.eq(level), "rmse_change_pct_mean"].item()
        rows.append(dict(
            method=name, fd_clean_trained_rank=int(fd.loc[["Random Forest","XGBoost","LSTM","GRU"]].RMSE.rank().loc[name]),
            ims_clean_trained_rank=int(ims.loc[["RF","XGB","LSTM","GRU"]].rmse_hours.rank().loc[family]),
            fd_rmse_improvement_vs_age_pct=100*(1-fd.loc[name,"RMSE"]/fd.loc["Age baseline","RMSE"]),
            ims_rmse_improvement_vs_mean_pct=100*(1-ims.loc[family,"rmse_hours"]/ims.loc["Mean","rmse_hours"]),
            fd_noise_030_rmse_change_pct=noise.loc[name,"RMSE_Change_Pct_mean"],
            ims_noise_030_rmse_change_pct=get("noise", .30),
            fd_missing_five_rmse_change_pct=missing.loc[name,"RMSE_Change_Pct_mean"],
            ims_missing_five_rmse_change_pct=get("missing", 5),
            fd_history_5_of_30_rmse_change_pct=100*(cap.loc[5,"RMSE"]/cap.loc[30,"RMSE"]-1),
            ims_history_1_of_7_rmse_change_pct=get("history", 1),
            fd_shift_vulnerability_rho=fd_rho.loc[name,"Spearman_Rho"],
            ims_shift_vulnerability_rho_min=rho.min(), ims_shift_vulnerability_rho_max=rho.max(),
            fd_validation_latency_ms_per_window=fd_timing.loc[name,"Inference_Time_Milliseconds_Per_Sample"],
            ims_cpu_ms_per_window_min=timing.cpu_per_window_median_ms.min(),
            ims_cpu_ms_per_window_max=timing.cpu_per_window_median_ms.max(),
            ims_model_bytes_min=timing.saved_model_bytes.min(), ims_model_bytes_max=timing.saved_model_bytes.max()))
    csv(pd.DataFrame(rows), RESULT / "cross_dataset_comparison.csv")
    return len(fd)
