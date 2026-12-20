"""Project overview and archived research dashboards."""
import streamlit as st

from . import chart, download, go
from ..evidence import CROSS, OFFICIAL, VALIDATION, table
from ..settings import FD, FD_RESULTS, IMS_BATCH, IMS_RESULTS, UNITS


def overview():
    st.title("Predictive Maintenance Analytics")
    st.markdown("#### Robust and Explainable Remaining Useful Life Prediction")
    st.write("A BTech capstone comparing remaining useful life estimates for simulated turbofan engines "
             "and physical bearing experiments. Explore clean performance, missing information, "
             "overestimation risk, and what each fitted model relies on.")
    st.button("Start a prediction", on_click=go, args=("Predict & Monitor",), type="primary")
    a, b, c = st.columns(3)
    a.metric("FD004 official · XGBoost", "35.67 cycles")
    b.metric("IMS balanced · GRU", "215.14 hours")
    c.metric("IMS pooled · Age baseline", "236.57 hours")
    st.caption("Archived benchmark RMSE · each result uses the displayed dataset and evaluation protocol")
    left, right = st.columns(2)
    with left:
        st.subheader("NASA C-MAPSS FD004")
        st.write("249 development trajectories and 248 official test engines, with six operating conditions "
                 "and two simulated degradation modes. RUL is measured in operating cycles.")
    with right:
        st.subheader("IMS Bearing")
        st.write("Three physical runs, twelve observed bearing trajectories, four documented failure trajectories, "
                 "and 9,428 valid held-out windows. RUL measures calendar hours to the documented recording endpoint.")
    st.subheader("Model families")
    st.write("Random Forest · XGBoost · LSTM · GRU")
    st.subheader("Research objectives")
    st.write("Compare frozen models with Mean, Median, and Age baselines. Measure robustness to input noise, "
             "omissions, and limited history. Examine asymmetric error, feature reliance, and computational cost.")


def performance(registry, dataset):
    st.title("Model Performance")
    st.caption("Archived research results · frozen checkpoints and evaluation cohorts")
    root = registry.root
    if dataset == FD:
        mode = st.radio("Benchmark", ("Official terminal · 248 engines", "Validation · 11,955 windows"),
                        horizontal=True)
        validation = mode.startswith("Validation")
        data = table(root, VALIDATION if validation else OFFICIAL).copy()
        st.caption("Original Batch 2 LSTM checkpoint." if validation else "Selected sensitivity LSTM at epoch 2.")
        metric = st.selectbox("Metric", ("RMSE", "MAE", "R2", "Mean_Error" if validation else "Bias", "NASA_Score"))
        x = "Model"
    else:
        mode = st.radio("Aggregation", ("Experiment-balanced · equal fold weight", "Pooled · equal window weight",
                                        "Individual held-out experiment"), horizontal=True)
        if mode.startswith("Individual"):
            fold = st.selectbox("Held-out experiment", ["set1", "set2", "set3"])
            folds = table(root, f"{IMS_RESULTS}/fold_metrics.csv")
            data = folds.loc[folds.experiment.eq(fold)]
        else:
            file = "pooled_metrics" if mode.startswith("Pooled") else "experiment_balanced_metrics"
            data = table(root, f"{IMS_RESULTS}/{file}.csv")
        metric = st.selectbox("Metric", ("rmse_hours", "mae_hours", "r2", "bias_hours", "asymmetric_penalty"))
        x = "method"
        st.warning("All four trained models had negative R² in every complete held-out IMS experiment.")
    chart(data.sort_values(metric), x=x, y=metric, color=x, key="benchmark",
          labels={x: "Model or baseline", metric: metric.replace("_", " ")})
    st.caption(f"Absolute errors and bias are reported in {UNITS[dataset]}. R² is dimensionless.")
    st.dataframe(data, hide_index=True, use_container_width=True)
    download("Export archived comparison", data.assign(Benchmark=mode), "archived-model-comparison.csv", "benchmark_export")
    tabs = st.tabs(["Extreme errors", "Uncertainty and seeds", "Computational efficiency"])
    with tabs[0]:
        file = f"{FD_RESULTS}/extreme_errors_top10.csv" if dataset == FD else f"{IMS_BATCH}/extreme_overestimation.csv"
        st.dataframe(table(root, file), hide_index=True, use_container_width=True)
    with tabs[1]:
        if dataset == FD:
            st.caption("Paired engine bootstrap intervals describe sampling variability for fixed official predictions.")
            data = table(root, f"{FD_RESULTS}/paired_bootstrap_model_differences.csv")
        else:
            st.caption("Training seeds 42, 43, and 44 describe retraining variability on fixed folds.")
            data = table(root, f"{IMS_RESULTS}/seed_metrics.csv")
            chart(data, x="seed", y="rmse_hours", color="method", facet_col="experiment", kind="line",
                  markers=True, key="seed_curves", labels={"rmse_hours": "RMSE (hours)"})
        st.dataframe(data, hide_index=True, use_container_width=True)
    with tabs[2]:
        if dataset == FD:
            cols = ["Model", "Training_Time_Seconds", "Inference_Time_Milliseconds_Per_Sample", "Model_Size_MiB"]
            data = table(root, VALIDATION)[cols]
            st.caption("Recorded FD004 validation workload. This archive uses the original Batch 2 checkpoints.")
        else:
            data = table(root, f"{IMS_RESULTS}/efficiency.csv")
            st.caption("Recorded IMS fold-specific CPU inference workload · batches of 128 windows.")
        st.dataframe(data, hide_index=True, use_container_width=True)


def cross_dataset(registry):
    st.title("Cross-Dataset Research")
    st.caption("Compare within-dataset rankings and relative changes")
    data = table(registry.root, CROSS)
    options = {
        "Clean model rank": ("clean_trained_rank", "RMSE rank"),
        "Baseline-relative performance": ("rmse_improvement_vs", "RMSE improvement (%)"),
        "Normalized noise": ("noise_030_rmse_change_pct", "RMSE change (%)"),
        "Five missing inputs": ("missing_five_rmse_change_pct", "RMSE change (%)"),
        "Shortest matched history": ("history_", "RMSE change (%)"),
    }
    choice = st.selectbox("Comparison", list(options))
    subset, y = options[choice]
    fields = [column for column in data if subset in column]
    plot = data[["method", *fields]].melt(id_vars="method", var_name="Dataset", value_name=y)
    plot["Dataset"] = plot.Dataset.map(lambda name: "FD004" if name.startswith("fd_") else "IMS balanced")
    chart(plot, x="Dataset", y=y, color="method", barmode="group", key="cross_comparison", labels={"method": "Model"})
    st.caption("FD004 compares with Age and IMS balanced compares with Mean. Positive baseline improvement favors "
               "the trained model. Positive perturbation change indicates higher error. IMS averages fold-relative changes.")
    st.subheader("Explainability agreement")
    columns = ["method", "fd_shift_vulnerability_rho", "ims_shift_vulnerability_rho_min", "ims_shift_vulnerability_rho_max"]
    st.dataframe(data[columns], hide_index=True, use_container_width=True)
    st.caption("Spearman agreement between archived shift importance and omission vulnerability. IMS shows the range across folds.")
    st.subheader("Computational trade-offs")
    st.caption("Recorded latency uses different validation workloads, batches, and feature dimensions. Interpret speed within each study.")
    columns = ["method", "fd_validation_latency_ms_per_window", "ims_cpu_ms_per_window_min", "ims_cpu_ms_per_window_max"]
    st.dataframe(data[columns], hide_index=True, use_container_width=True)
    download("Export cross-dataset evidence", data, "cross-dataset-research.csv", "cross_export")


def methodology(registry):
    st.title("Methodology and Limitations")
    st.subheader("Prediction contracts")
    st.markdown(
        "**FD004.** The fitting-only setting scaler and six-regime K-means determine the operating regime. "
        "The app applies saved regime means and safe scales to 17 sensors and uses 30 trailing cycles. "
        "The official result uses one terminal window for each of 248 engines.\n\n"
        "**IMS Bearing.** Each outer fold holds out one experiment. Models and their feature selectors and scalers "
        "are paired by fold. Clean windows use seven consecutive eligible snapshots with gaps of at most 15 minutes. "
        "The target is calendar time to the documented recording endpoint. Set 3 excludes 1,876 later archived "
        "observations from its primary labels. The exact physical failure time and shaft running time through gaps "
        "are unknown."
    )
    st.subheader("Interpretation")
    st.write("All trained IMS models had negative R² in every complete held-out experiment. The three independent "
             "runs limit generalization, and overlapping windows share observations. Two documented trajectories "
             "share the Set 1 rig and endpoint.")
    st.write("FD004’s NASA score uses an exponential asymmetric cost in cycles. IMS uses a fold-normalized linear "
             "penalty in hours. Interpret each cost within its benchmark. Importance and perturbation results "
             "describe reliance of fitted models under specific inputs.")
    st.subheader("Research prototype")
    st.write("The app performs on-demand inference from historical replay and uploaded observations. It has no "
             "industrial telemetry connection, calibrated failure probabilities, or industrial deployment validation.")
    st.caption(f"Startup verified {len(registry.frozen)} unique manifest-backed artifact hashes "
               f"and located {len(registry.required)} required files in the read-only source.")
