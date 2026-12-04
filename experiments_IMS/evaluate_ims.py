"""Score frozen IMS models and independently verify the saved benchmark."""
from itertools import combinations
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from train_ims import (
    BASE, CONFIG, DATA, EXP, GRIDS, MODELS, RESULTS, ROOT, RUNS, SEEDS,
    baseline_predict, digest, load, predict, read_json, reload_model,
    starts, verify_hashes, write_json,
)

METHODS = (*BASE, *GRIDS)
PRIMARY = SEEDS[0]
REL_TOL, ABS_TOL = 1e-7, 1e-6
METRIC_NAMES = ("rmse_hours", "mae_hours", "r2", "bias_hours",
                "overestimation_pct", "max_overestimation_hours", "asymmetric_penalty")
FIGURES = EXP / "figures" / "batch_b"
OUTER = RESULTS / "outer"


def csv(frame, path):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def stats(rows):
    y = rows.actual_hours.to_numpy()
    estimate = rows.prediction_hours.to_numpy()
    error = estimate - y
    return dict(n=len(rows), rmse_hours=np.sqrt(np.mean(error ** 2)),
                mae_hours=np.abs(error).mean(), r2=r2_score(y, estimate) if len(y) > 1 else np.nan,
                bias_hours=error.mean(), overestimation_pct=100 * (error > 0).mean(),
                max_overestimation_hours=np.maximum(error, 0).max(),
                asymmetric_penalty=rows.penalty.mean())


def grouped(frame, keys):
    return pd.DataFrame([dict(zip(keys, key if isinstance(key, tuple) else (key,)),
                              **stats(rows))
                         for key, rows in frame.groupby(keys, sort=False)])


def time_batch(operation, size):
    for _ in range(3):
        operation()
    elapsed = []
    for _ in range(15):
        before = perf_counter()
        operation()
        elapsed.append((perf_counter() - before) * 1e3)
    return dict(cpu_batch_size=size, cpu_batch_median_ms=float(np.median(elapsed)),
                cpu_batch_p95_ms=float(np.quantile(elapsed, .95)),
                cpu_per_window_median_ms=float(np.median(elapsed)) / size)


def evaluate_fold(test):
    dest = MODELS / test
    arrays, meta = load(DATA / f"test_{test}" / "outer_refit", "test")
    actual = arrays["y_hours"]
    beginnings = starts()
    baseline = read_json(dest / "baselines.json")
    near, mid = baseline["fit_stage_thresholds"]
    metadata = meta[["experiment", "bearing", "timestamp", "failure_type"]].copy()
    metadata["actual_hours"] = actual
    metadata["stage"] = np.select([actual <= near, actual <= mid], ["near", "middle"], default="far")
    common = {name: value[:128] for name, value in arrays.items()}
    sample = meta.iloc[:128]
    predictions, efficiency = [], []
    for family in METHODS:
        seeds = (PRIMARY,) if family in BASE else SEEDS
        for seed in seeds:
            if family in BASE:
                output = baseline_predict(family, baseline, meta, beginnings)
                timing = time_batch(lambda: baseline_predict(family, baseline, sample, beginnings), len(sample))
                resource = dict(training_seconds=np.nan, training_device="fit summary",
                                trainable_parameters=np.nan, saved_model_bytes=(dest / "baselines.json").stat().st_size,
                                saved_model_scope="shared baseline parameter file")
            else:
                info = read_json(dest / f"{family}_{seed}.json")
                model = reload_model(info)
                output = predict(family, model, arrays, info)
                timing = time_batch(lambda: predict(family, model, common, info), len(sample))
                resource = dict(training_seconds=info["seconds"], training_device=info["training_device"],
                                trainable_parameters=info["parameters"],
                                saved_model_bytes=(ROOT / info["model_file"]).stat().st_size,
                                saved_model_scope="individual checkpoint")
            assert np.isfinite(output).all() and (output >= 0).all()
            error = output - actual
            part = metadata.assign(method=family, seed=seed, prediction_hours=output, error_hours=error,
                                   penalty=np.where(error > 0, 2 * error, -error) / baseline["median"])
            predictions.append(part)
            efficiency.append(dict(experiment=test, method=family, seed=seed,
                                   feature_count=arrays["X_seq"].shape[-1], **resource, **timing))
    csv(pd.concat(predictions, ignore_index=True), OUTER / f"{test}_predictions.csv")
    csv(pd.DataFrame(efficiency), OUTER / f"{test}_efficiency.csv")
    print(test, "outer evaluated", flush=True)


def summarize(predictions):
    primary = predictions[predictions.seed.eq(PRIMARY)]
    folds = grouped(primary, ["experiment", "method"])
    bearings = grouped(primary, ["experiment", "bearing", "failure_type", "method"])
    pooled = grouped(primary, ["method"])
    balanced = folds.groupby("method", as_index=False)[list(METRIC_NAMES)].mean()
    counts = folds.groupby("method").n.sum()
    balanced["n_windows"] = balanced.method.map(counts)
    balanced["n_experiments"] = len(RUNS)
    stages = grouped(primary, ["experiment", "stage", "method"])
    stage_counts = stages[["experiment", "stage", "n"]].drop_duplicates()
    csv(stage_counts, OUTER / "stage_coverage.csv")
    seeds = grouped(predictions[predictions.method.isin(GRIDS)], ["experiment", "method", "seed"])
    seed_summary = seeds.groupby(["experiment", "method"], as_index=False).agg(
        rmse_mean_hours=("rmse_hours", "mean"), rmse_seed_sd_hours=("rmse_hours", "std"),
        mae_mean_hours=("mae_hours", "mean"), mae_seed_sd_hours=("mae_hours", "std"),
        r2_mean=("r2", "mean"), r2_seed_sd=("r2", "std"))
    by_seed_balanced = seeds.groupby(["method", "seed"], as_index=False)[list(METRIC_NAMES)].mean()
    balanced_seed_summary = by_seed_balanced.groupby("method", as_index=False).agg(
        rmse_mean_hours=("rmse_hours", "mean"), rmse_seed_sd_hours=("rmse_hours", "std"),
        mae_mean_hours=("mae_hours", "mean"), mae_seed_sd_hours=("mae_hours", "std"))
    pairs = []
    for test, rows in primary.groupby("experiment"):
        paired = rows.pivot(index=["bearing", "timestamp"], columns="method", values="error_hours")
        for a, b in combinations(METHODS, 2):
            delta = paired[a].abs() - paired[b].abs()
            pairs.append(dict(experiment=test, method_a=a, method_b=b, windows=len(delta),
                              mean_absolute_error_difference_hours=delta.mean(),
                              median_absolute_error_difference_hours=delta.median(),
                              a_lower_absolute_error_pct=100 * delta.lt(0).mean()))
    top = primary[primary.error_hours.gt(0)].sort_values("error_hours", ascending=False)
    top = top.groupby(["experiment", "method"], sort=False).head(5)
    tables = dict(fold_metrics=folds, bearing_metrics=bearings, pooled_metrics=pooled,
                  experiment_balanced_metrics=balanced, stage_metrics=stages, seed_metrics=seeds,
                  seed_summary=seed_summary, seed_experiment_balanced=by_seed_balanced,
                  seed_experiment_balanced_summary=balanced_seed_summary,
                  paired_errors=pd.DataFrame(pairs), extreme_overestimation=top)
    for name, table in tables.items():
        csv(table, OUTER / f"{name}.csv")
    return primary, folds, balanced


def verify_saved(*, write_report=False):
    for name, expected in read_json(CONFIG / "outer_evaluation_inputs.json")["sha256"].items():
        assert digest(ROOT / name) == expected, name
    verified_predictions = 0
    checkpoint_count = 0
    beginnings = starts()
    all_primary = []
    for test in RUNS:
        freeze = read_json(CONFIG / f"{test}_freeze.json")
        verify_hashes(freeze)
        dest = MODELS / test
        arrays, metadata = load(DATA / f"test_{test}" / "outer_refit", "test")
        baseline = read_json(dest / "baselines.json")
        saved = pd.read_csv(OUTER / f"{test}_predictions.csv", parse_dates=["timestamp"], float_precision="round_trip")
        reference_span = metadata[["experiment", "bearing", "timestamp", "failure_type"]].reset_index(drop=True)
        for method in METHODS:
            for seed in ((PRIMARY,) if method in BASE else SEEDS):
                rows = saved[(saved.method == method) & (saved.seed == seed)].reset_index(drop=True)
                pd.testing.assert_frame_equal(rows[reference_span.columns], reference_span)
                if method in BASE:
                    regenerated = baseline_predict(method, baseline, metadata, beginnings)
                else:
                    info = read_json(dest / f"{method}_{seed}.json")
                    regenerated = predict(method, reload_model(info), arrays, info)
                    checkpoint_count += 1
                np.testing.assert_array_equal(rows.actual_hours, arrays["y_hours"])
                np.testing.assert_allclose(rows.prediction_hours, regenerated, rtol=REL_TOL, atol=ABS_TOL)
                error = rows.prediction_hours - rows.actual_hours
                np.testing.assert_array_equal(rows.error_hours, error)
                np.testing.assert_allclose(rows.penalty, np.where(error > 0, 2 * error, -error) /
                                           baseline["median"], rtol=REL_TOL, atol=ABS_TOL)
                verified_predictions += len(rows)
        all_primary.append(saved[saved.seed.eq(PRIMARY)])
    primary = pd.concat(all_primary, ignore_index=True)

    def independent(data):
        actual, estimate = data.actual_hours.to_numpy(), data.prediction_hours.to_numpy()
        error = estimate - actual
        return np.array([mean_squared_error(actual, estimate) ** .5, mean_absolute_error(actual, estimate),
                         r2_score(actual, estimate), estimate.mean() - actual.mean(),
                         np.count_nonzero(error > 0) * 100 / len(actual), max(0, error.max()),
                         data.penalty.sum() / len(data)])

    checks = {
        "fold_metrics": ["experiment", "method"],
        "bearing_metrics": ["experiment", "bearing", "failure_type", "method"],
        "pooled_metrics": ["method"],
        "experiment_balanced_metrics": ["method"],
    }
    for name, groups in checks.items():
        table = pd.read_csv(OUTER / f"{name}.csv")
        for row in table.to_dict("records"):
            mask = np.logical_and.reduce([primary[key].eq(row[key]) for key in groups])
            subset = primary[mask]
            expected = independent(subset)
            if name == "experiment_balanced_metrics":
                expected = np.mean([independent(part) for _, part in subset.groupby("experiment")], axis=0)
            np.testing.assert_allclose([row[metric] for metric in METRIC_NAMES], expected,
                                       rtol=REL_TOL, atol=ABS_TOL)
            assert row.get("n", row.get("n_windows")) == len(subset)
    report = dict(status="passed", checkpoints=checkpoint_count, baseline_definitions=len(BASE) * len(RUNS),
                  reproduced_prediction_rows=verified_predictions, relative_tolerance=REL_TOL,
                  absolute_tolerance_hours=ABS_TOL, independently_recalculated=list(checks),
                  verified_freeze_artifacts=sum(len(read_json(CONFIG / f"{run}_freeze.json")["artifacts"])
                                                for run in RUNS))
    if write_report:
        write_json(OUTER / "verification.json", report)
    return report


def plot(primary, folds, balanced):
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": .22})
    fig, axes = plt.subplots(3, 3, figsize=(13, 11), layout="constrained")
    colors = dict(zip(METHODS, plt.get_cmap("tab10").colors))
    for index, (run, group) in enumerate(primary.groupby("experiment")):
        actual = group.actual_hours
        limit = max(actual.max(), group.prediction_hours.max())
        axes[index, 0].plot([0, limit], [0, limit], linestyle="--", color="black", linewidth=.9)
        for method, rows in group.groupby("method"):
            color = colors[method]
            axes[index, 0].scatter(rows.actual_hours, rows.prediction_hours, s=3, alpha=.32,
                                   color=color, label=method, rasterized=True)
            residual = np.sort(rows.error_hours)
            axes[index, 1].plot(residual, np.arange(1, len(rows)+1)/len(rows), color=color)
            if method in GRIDS:
                for _, bearing in rows.groupby("bearing"):
                    ordered = bearing.sort_values("actual_hours")
                    axes[index, 2].plot(ordered.actual_hours, ordered.prediction_hours, lw=.75, color=color)
        axes[index, 0].set(ylabel=f"{run.upper()} predicted RUL (h)", xlabel="Actual RUL (h)")
        axes[index, 1].axvline(0, color="black", ls="--", lw=.8)
        axes[index, 1].set(xlabel="Signed error (h)", ylabel="Empirical cumulative fraction")
        axes[index, 2].plot([0, limit], [0, limit], linestyle="--", color="black", linewidth=.9)
        axes[index, 2].set(xlabel="Actual RUL (h)", ylabel="Trained models' predictions (h)")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.savefig(FIGURES / "predictions_and_residuals.png")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    folds.pivot(index="experiment", columns="method", values="rmse_hours").reindex(columns=METHODS).plot.bar(
        ax=axes[0], rot=0, color=[colors[method] for method in METHODS])
    axes[0].set(ylabel="RMSE (hours)", xlabel="Held-out experiment")
    axes[0].legend(fontsize=7)
    balanced.set_index("method").loc[list(METHODS), "rmse_hours"].plot.bar(
        ax=axes[1], rot=0, color=[colors[method] for method in METHODS])
    axes[1].set(ylabel="Mean experiment RMSE (hours)", xlabel="")
    fig.savefig(FIGURES / "model_comparison.png")
    plt.close(fig)
    seeds = pd.read_csv(OUTER / "seed_metrics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, (run, group) in zip(axes, seeds.groupby("experiment")):
        for method, rows in group.groupby("method"):
            ax.plot(rows.seed, rows.rmse_hours, marker="o", label=method, color=colors[method])
        ax.set(title=run.upper(), xticks=SEEDS, xlabel="Training seed", ylabel="RMSE (hours)")
    axes[0].legend(fontsize=8)
    fig.savefig(FIGURES / "seed_sensitivity.png")
    plt.close(fig)


def selection_tables():
    scores, inner_history, final_history = [], [], []
    for test in RUNS:
        for family in GRIDS:
            selection = read_json(CONFIG / f"{test}_{family}_selection.json")
            for candidate in selection["candidates"]:
                for direction in candidate["directions"]:
                    identity = dict(outer_test=test, method=family, candidate=candidate["candidate"],
                                    fitting_experiment=direction["fit"], validation=direction["validation"])
                    scores.append(dict(**identity, params=json.dumps(candidate["params"]),
                                       selected=candidate["candidate"] == selection["selected"],
                                       validation_rmse_hours=direction["validation_rmse"],
                                       equal_experiment_rmse_hours=candidate["inner_rmse"],
                                       inner_best_budget=direction["best"],
                                       proposed_outer_budget=candidate["final_budget"]))
                    inner_history.extend(dict(**identity, **step) for step in direction["history"])
            for seed in SEEDS:
                info = read_json(MODELS / test / f"{family}_{seed}.json")
                final_history.extend(dict(experiment=test, method=family, seed=seed, **step)
                                     for step in info["history"])
    csv(pd.DataFrame(scores), RESULTS / "inner" / "candidate_selection.csv")
    csv(pd.DataFrame(inner_history), RESULTS / "inner" / "training_histories.csv")
    csv(pd.DataFrame(final_history), OUTER / "refit_histories.csv")


def main():
    OUTER.mkdir(parents=True, exist_ok=True)
    for test in RUNS:
        verify_hashes(read_json(CONFIG / f"{test}_freeze.json"))
    scoring_inputs = [ROOT / "processed_IMS" / "recording_audit.csv"]
    for test in RUNS:
        fold = DATA / f"test_{test}" / "outer_refit"
        scoring_inputs.extend([fold / "test.npz", fold / "test_metadata.csv",
                               CONFIG / f"{test}_freeze.json"])
    scoring_spec = dict(sha256={path.relative_to(ROOT).as_posix(): digest(path)
                               for path in scoring_inputs}, primary_seed=PRIMARY,
                        asymmetric_overestimate_weight=2, asymmetric_underestimate_weight=1,
                        asymmetric_scale="outer fit RUL median in hours")
    scoring_manifest = CONFIG / "outer_evaluation_inputs.json"
    if scoring_manifest.exists():
        assert read_json(scoring_manifest) == scoring_spec
    else:
        write_json(scoring_manifest, scoring_spec)
    selection_tables()
    for test in RUNS:
        evaluate_fold(test)
    predictions = pd.concat([pd.read_csv(OUTER / f"{test}_predictions.csv",
                                         float_precision="round_trip") for test in RUNS], ignore_index=True)
    primary, folds, balanced = summarize(predictions)
    efficiency = pd.concat([pd.read_csv(OUTER / f"{test}_efficiency.csv") for test in RUNS], ignore_index=True)
    csv(efficiency, OUTER / "efficiency.csv")
    plot(primary, folds, balanced)
    print(verify_saved(write_report=True), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true",
                        help="Verify existing checkpoints and outputs without rewriting artifacts.")
    if parser.parse_args().verify_only:
        print(json.dumps(verify_saved(), indent=2))
    else:
        main()
