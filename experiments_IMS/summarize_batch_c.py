"""Verify frozen Batch C outputs and build publication tables and figures."""
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from compare_batch_c import cross_dataset
from evaluate_ims import ABS_TOL, METRIC_NAMES, REL_TOL, csv, grouped
from run_batch_c import CONF, DEST, HISTORY, MISSING, NOISE, PERTURB, RESULT, SCENARIO
from train_ims import CONFIG, DATA, GRIDS, MODELS, ROOT, RUNS, SEEDS, digest, read_json, verify_hashes, write_json

RMSE = "rmse_hours"
MAE = "mae_hours"
DELTA = ["rmse_delta_hours", "mae_delta_hours", "rmse_change_pct", "mae_change_pct"]
EFFECT = [*METRIC_NAMES, *DELTA, "mean_absolute_prediction_change_hours"]


def read(name, folder=RESULT):
    return pd.read_csv(folder / f"{name}.csv", float_precision="round_trip")


def independent(actual, predicted, denominator):
    error = predicted - actual
    return [np.sqrt(mean_squared_error(actual, predicted)), mean_absolute_error(actual, predicted),
            r2_score(actual, predicted), np.mean(error), 100 * np.count_nonzero(error > 0) / len(actual),
            max(0, error.max()), (np.abs(error) + np.maximum(error, 0)).mean() / denominator]


def verify():
    source = read_json(CONF / "plan.json")["sha256"]
    assert all(digest(ROOT / name) == expected for name, expected in source.items())
    old = read_json(CONFIG / "batch_b_artifact_hashes.json")["sha256"]
    differences = [name for name, expected in old.items() if digest(ROOT / name) != expected]
    publication_metadata = "experiments_IMS/configuration/batch_b_environment.json"
    allowed = {"06_IMS_Model_Development.ipynb", "PROGRESS_IMS.md"}
    if digest(ROOT / publication_metadata) == "9e614e3978daa6cf3126aee05d54163d516bfa169b5d83637c4a7265eefd4fcc":
        allowed.add(publication_metadata)
    assert set(differences) <= allowed, differences
    fd = read_json(ROOT / "experiments_FD004/batch3/configuration/frozen_models.json")["models"]
    assert all(digest(ROOT / info["path"]) == info["sha256"] for info in fd.values())
    counts = {}
    for run in RUNS:
        verify_hashes(read_json(CONFIG / f"{run}_freeze.json"))
        artifacts = read_json(CONF / f"{run}_complete.json")
        assert all(digest(DEST / name) == expected for name, expected in artifacts.items())
        index, metrics = read(f"{run}_prediction_index"), read(f"{run}_metrics")
        test, development = (read(f"{run}_{group}_samples") for group in ("test", "development"))
        assert len(test) == dict(zip(RUNS, (4026, 978, 4424)))[run]
        names = read_json(DATA / f"test_{run}/outer_refit/preprocessing.json")["feature_names"]
        expected = {
            "noise": {(s, float(x)) for s in PERTURB for x in NOISE},
            "missing": {(s, float(x)) for s in PERTURB for x in MISSING},
            "history": {(0, float(x)) for x in HISTORY}}
        tests = index[index.scope.eq("test")]
        assert set(zip(tests.method, tests.training_seed)) == {(family, seed) for family in GRIDS for seed in SEEDS}
        for _, scenarios in tests.groupby(["method", "training_seed"]):
            for name, levels in expected.items():
                subset = scenarios[scenarios.scenario.eq(name)]
                assert len(subset) == len(levels) and set(zip(subset.perturbation_seed, subset.level)) == levels
            assert set(scenarios.loc[scenarios.scenario.eq("vulnerability"), "feature"]) == set(names)
        for _, feature_rows in index[index.scenario.eq("shift")].groupby("method"):
            assert set(zip(feature_rows.feature, feature_rows.perturbation_seed)) == {
                (feature, seed) for feature in names for seed in PERTURB}
        masks = read(f"{run}_feature_masks", CONF)
        assert len(masks) == len(PERTURB) * len(MISSING)
        for row in masks.itertuples():
            indices = np.random.default_rng(row.perturbation_seed).permutation(len(names))[:row.count]
            assert ("" if pd.isna(row.indices) else str(row.indices)) == "|".join(map(str, indices))
            assert ("" if pd.isna(row.features) else row.features) == "|".join(names[i] for i in indices)
        shap = read(f"{run}_treeshap_samples")
        np.testing.assert_allclose(shap[names].sum(axis=1) + shap.base, shap.raw_margin, rtol=2e-5, atol=2e-4)
        denominator = read_json(MODELS / run / "baselines.json")["median"]
        saved = read(f"{run}_predictions", ROOT / "experiments_IMS/results/outer")
        assert not index.duplicated(SCENARIO).any()
        lookup = metrics.groupby(SCENARIO, sort=False).indices
        rows_checked = vectors_checked = 0
        with np.load(RESULT / f"{run}_predictions.npz", allow_pickle=False) as archive:
            assert set(archive.files) == set(index.array)
            clean = index[index.scenario.eq("clean")].set_index(["scope", "method", "training_seed"]).array
            for row in index.to_dict("records"):
                scope, method, seed = (row[field] for field in ("scope", "method", "training_seed"))
                sample = test if scope == "test" else development
                predicted = archive[row["array"]]
                original = archive[clean.loc[(scope, method, seed)]]
                assert len(predicted) == len(sample) == row["n"] and np.isfinite(predicted).all()
                assert (predicted >= 0).all()
                if scope == "test" and row["scenario"] == "clean":
                    reference = saved[saved.method.eq(method) & saved.seed.eq(seed)]
                    np.testing.assert_allclose(reference.prediction_hours, predicted, rtol=REL_TOL, atol=ABS_TOL)
                    np.testing.assert_array_equal(reference.actual_hours, sample.actual_hours)
                if (row["scenario"], row["level"]) in {("noise", 0), ("missing", 0), ("history", 7)}:
                    np.testing.assert_allclose(predicted, original, rtol=REL_TOL, atol=ABS_TOL)
                group = metrics.iloc[lookup[tuple(row[field] for field in SCENARIO)]]
                for entry in group.to_dict("records"):
                    selection = np.ones(len(sample), bool)
                    if entry["stratum"] == "bearing":
                        selection = sample.bearing.eq(int(entry["subgroup"])).to_numpy()
                    actual, estimated = sample.actual_hours.to_numpy()[selection], predicted[selection]
                    assert len(actual) == entry["n"]
                    expected_metrics = independent(actual, estimated, denominator)
                    expected_metrics.append(np.abs(estimated - original[selection]).mean())
                    np.testing.assert_allclose(
                        [entry[k] for k in (*METRIC_NAMES, "mean_absolute_prediction_change_hours")],
                        expected_metrics, rtol=REL_TOL, atol=ABS_TOL)
                    rows_checked += 1
                vectors_checked += len(predicted)
        assert rows_checked == len(metrics)
        counts[run] = dict(input_windows=len(test), prediction_vectors=len(index),
                           prediction_values=vectors_checked, metric_rows=rows_checked, shap_windows=len(shap))
    return dict(status="passed", folds=counts, preserved_batch_b_inventory_entries=len(old)-len(differences),
                historical_inventory_differences=differences, fd004_frozen_paths=len({v["path"] for v in fd.values()}),
                batch_b=read_json(CONF / "input_verification.json")["benchmark"])


def summaries(raw):
    baseline_keys = ["scope", "experiment", "method", "training_seed", "stratum", "subgroup"]
    clean = raw[raw.scenario.eq("clean")].set_index(baseline_keys)
    raw = raw.join(clean[[RMSE, MAE]].add_suffix("_clean"), on=baseline_keys)
    for metric in ("rmse", "mae"):
        raw[f"{metric}_delta_hours"] = raw[f"{metric}_hours"] - raw[f"{metric}_hours_clean"]
        raw[f"{metric}_change_pct"] = np.where(
            raw[f"{metric}_hours_clean"] > 0,
            100 * raw[f"{metric}_delta_hours"] / raw[f"{metric}_hours_clean"], np.nan)
    csv(raw, RESULT / "all_metrics_and_paired_clean_deltas.csv")
    robustness = raw[raw.scenario.isin(["noise", "missing", "history", "axis_outage"])].copy()
    folds = robustness[robustness.stratum.eq("experiment")]
    base = ["method", "training_seed", "scenario", "level"]
    balanced = folds[~folds.scenario.eq("axis_outage")].groupby(
        [*base, "perturbation_seed"], as_index=False)[EFFECT].mean()
    csv(balanced, RESULT / "balanced_repetitions.csv")
    desc = ["experiment", "stratum", "subgroup", *base]
    for name, frame, keys in [("per_fold_and_bearing", robustness, desc), ("balanced", balanced, base)]:
        table = frame.groupby(keys).agg({metric: ["mean", "std"] for metric in EFFECT})
        table.columns = ["_".join(pair) for pair in table.columns]
        csv(table.reset_index(), RESULT / f"robustness_{name}.csv")
    stability = balanced.groupby(["method", "scenario", "level", "training_seed"], as_index=False)[EFFECT].mean()
    csv(stability, RESULT / "training_seed_repetitions.csv")
    spread = stability.groupby(["method", "scenario", "level"])[EFFECT].agg(["mean", "std"])
    spread.columns = ["_".join(pair) for pair in spread.columns]
    csv(spread.reset_index(), RESULT / "training_seed_stability.csv")
    pairing = []
    for keys, part in balanced.groupby(["scenario", "level", "training_seed", "perturbation_seed"]):
        by_method = part.set_index("method")
        for first, second in combinations(GRIDS, 2):
            pairing.append(dict(zip(["scenario", "level", "training_seed", "perturbation_seed"], keys),
                                method_a=first, method_b=second,
                                rmse_a_minus_b_hours=by_method.loc[first, RMSE]-by_method.loc[second, RMSE],
                                mae_a_minus_b_hours=by_method.loc[first, MAE]-by_method.loc[second, MAE]))
    csv(pd.DataFrame(pairing), RESULT / "paired_model_gaps.csv")
    shift = raw[raw.scenario.eq("shift")].groupby(["experiment", "method", "feature"],
             as_index=False)[EFFECT].mean()
    shift["rmse_rank"] = shift.groupby(["experiment", "method"]).rmse_delta_hours.rank(ascending=False)
    shift["percentile_rank"] = 1 - (shift.rmse_rank-1) / (
        shift.groupby(["experiment", "method"]).rmse_rank.transform("size")-1)
    csv(shift, RESULT / "feature_importance_by_fold.csv")
    ranking = shift.groupby(["method", "feature"], as_index=False).agg(
        folds=("experiment", "size"), rank_percentile_mean=("percentile_rank", "mean"),
        rank_percentile_sd=("percentile_rank", "std"), rmse_delta_mean_hours=("rmse_delta_hours", "mean"),
        mae_delta_mean_hours=("mae_delta_hours", "mean"),
        prediction_change_mean_hours=("mean_absolute_prediction_change_hours", "mean"))
    csv(ranking.sort_values(["method", "rank_percentile_mean"], ascending=[True, False]),
        RESULT / "feature_importance_summary.csv")
    vulnerability = raw[raw.scenario.eq("vulnerability") & raw.stratum.eq("experiment")]
    csv(vulnerability, RESULT / "single_feature_vulnerability.csv")
    agreements = []

    def agreement(kind, context, first, second, left, right):
        pairs = pd.concat([left.rename("left"), right.rename("right")], axis=1).dropna()
        rho = pairs.left.corr(pairs.right, method="spearman") if min(pairs.nunique()) > 1 else np.nan
        agreements.append(dict(comparison=kind, context=context, first=first, second=second,
                               shared_features=len(pairs), spearman_rho=rho))

    shap_metrics = []
    for run in RUNS:
        samples = read(f"{run}_treeshap_samples")
        names = read_json(DATA / f"test_{run}/outer_refit/preprocessing.json")["feature_names"]
        # Give each sampled development trajectory equal weight.
        importance = samples.groupby(["experiment", "bearing"])[names].apply(lambda x: x.abs().mean()).mean()
        for feature, value in importance.items():
            shap_metrics.append(dict(experiment=run, feature=feature, mean_abs_contribution_hours=value))
        by_model = shift[shift.experiment.eq(run)].pivot(index="feature", columns="method", values="rmse_delta_hours")
        for a, b in combinations(GRIDS, 2):
            agreement("between_methods", run, a, b, by_model[a], by_model[b])
        for family in GRIDS:
            outage = vulnerability.query("experiment == @run and method == @family and training_seed == 42")
            effect = outage.set_index("feature").rmse_delta_hours
            agreement("shift_vs_zero_imputation", run, family, family, by_model[family], effect)
            if family == "XGB":
                agreement("treeshap_vs_zero_imputation", run, family, family, importance, effect)
                agreement("treeshap_vs_shift", run, family, family, importance, by_model[family])
    for family in GRIDS:
        by_fold = shift[shift.method.eq(family)].pivot(index="feature", columns="experiment", values="rmse_delta_hours")
        for a, b in combinations(RUNS, 2):
            agreement("between_folds", family, a, b, by_fold[a], by_fold[b])
    csv(pd.DataFrame(agreements), RESULT / "importance_rank_agreement.csv")
    shap_summary = pd.DataFrame(shap_metrics)
    shap_summary["rank"] = shap_summary.groupby("experiment").mean_abs_contribution_hours.rank(ascending=False)
    csv(shap_summary.sort_values(["experiment", "rank"]), RESULT / "treeshap_feature_importance.csv")


def stages():
    residual = pd.concat([read(f"{run}_residuals") for run in RUNS], ignore_index=True)
    fields = ["experiment", "bearing", "failure_type", "stage", "method"]
    for name, keys in [("stage_bearing_metrics", fields),
                       ("stage_fold_metrics", ["experiment", "stage", "method"])]:
        table = grouped(residual, keys)
        counts = residual.groupby(keys).error_hours.quantile([.05, .5, .95]).unstack().reset_index()
        counts = counts.rename(columns={.05: "residual_p05", .5: "residual_median", .95: "residual_p95"})
        csv(table.merge(counts, on=keys, validate="one_to_one"), RESULT / f"{name}.csv")
    coverage = residual.query("method == 'RF'").groupby(fields[:-1]).size().rename("n")
    coverage = coverage.unstack("stage", fill_value=0).reindex(columns=["early", "intermediate", "late"], fill_value=0)
    csv(coverage.reset_index(), RESULT / "relative_stage_coverage.csv")
    extreme = residual[residual.error_hours.gt(0)].sort_values("error_hours", ascending=False)
    csv(extreme.groupby(["experiment", "bearing", "method"]).head(5), RESULT / "extreme_overestimation.csv")


def verify_stages():
    parts = []
    for run in RUNS:
        rows = read(f"{run}_residuals")
        reference = read(f"{run}_predictions", ROOT / "experiments_IMS/results/outer")
        order = ["method", "bearing", "timestamp"]
        expected = reference[reference.seed.eq(42)].sort_values(order).reset_index(drop=True)
        rows = rows.sort_values(order).reset_index(drop=True)
        pd.testing.assert_frame_equal(rows[["method", "bearing", "timestamp", "actual_hours"]],
                                      expected[["method", "bearing", "timestamp", "actual_hours"]])
        np.testing.assert_allclose(rows.prediction_hours, expected.prediction_hours, rtol=REL_TOL, atol=ABS_TOL)
        np.testing.assert_allclose(rows.error_hours, rows.prediction_hours - rows.actual_hours,
                                   rtol=REL_TOL, atol=ABS_TOL)
        expected_stage = np.select([rows.relative_rul.le(1/3), rows.relative_rul.le(2/3)],
                                   ["late", "intermediate"], default="early")
        np.testing.assert_array_equal(rows.stage, expected_stage)
        parts.append(rows)
    rows = pd.concat(parts, ignore_index=True)
    checks = 0
    for name, keys in [
        ("stage_bearing_metrics", ["experiment", "bearing", "failure_type", "stage", "method"]),
        ("stage_fold_metrics", ["experiment", "stage", "method"]),
    ]:
        table = read(name).set_index(keys)
        for key, part in rows.groupby(keys):
            entry = table.loc[key]
            median = read_json(MODELS / key[0] / "baselines.json")["median"]
            expected = independent(part.actual_hours.to_numpy(), part.prediction_hours.to_numpy(), median)
            np.testing.assert_allclose(entry[list(METRIC_NAMES)].to_numpy(dtype=float), expected,
                                       rtol=REL_TOL, atol=ABS_TOL)
            assert entry["n"] == len(part)
            checks += 1
    return checks


def figures():
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 10})
    palette = dict(zip(GRIDS, ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]))

    def save(fig, name):
        for suffix in ("png", "pdf"):
            fig.savefig(DEST / "figures" / f"{name}.{suffix}", dpi=320, bbox_inches="tight")
        plt.close(fig)

    combined = read("robustness_balanced").query("training_seed == 42")
    for scenario, xlabel in [("noise", "Normalized feature noise SD"), ("missing", "Features imputed"),
                             ("history", "Observed snapshots")]:
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), layout="constrained")
        for family, color in palette.items():
            subset = combined.query("scenario == @scenario and method == @family").sort_values("level")
            for ax, metric, label in zip(axes, (RMSE, MAE), ("RMSE", "MAE")):
                ax.errorbar(subset.level, subset[f"{metric}_mean"],
                            yerr=subset[f"{metric}_std"].fillna(0), marker="o", capsize=3,
                            color=color, label=family)
                ax.set(xlabel=xlabel, ylabel=f"Experiment-balanced {label} (h)", xticks=subset.level)
        axes[0].legend(frameon=True)
        save(fig, scenario)
    residuals = pd.concat([read(f"{run}_residuals") for run in RUNS])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharey=True, layout="constrained")
    for run, ax in zip(RUNS, axes):
        subset = residuals.query("experiment == @run")
        ax.boxplot([subset.loc[subset.method.eq(family), "error_hours"] for family in GRIDS],
                   tick_labels=list(GRIDS), showfliers=False)
        ax.axhline(0, color="#333333", linewidth=.8)
        ax.set_title(run.title())
    axes[0].set_ylabel("Prediction minus actual RUL (h)")
    save(fig, "residual_distributions")
    ranks = read("feature_importance_summary")
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.5), layout="constrained")
    for (family, color), ax in zip(palette.items(), axes.flat):
        top = ranks.query("method == @family").head(5).iloc[::-1]
        ax.barh(top.feature.str.replace("_", " "), top.rank_percentile_mean, color=color)
        ax.set(title=family, xlim=(0, 1.04), xlabel="Mean within-fold rank percentile")
    save(fig, "feature_importance")


def main():
    report = verify()
    summaries(pd.concat([read(f"{run}_metrics") for run in RUNS], ignore_index=True))
    stages()
    report["stage_metric_rows_recalculated"] = verify_stages()
    figures()
    report["fd004_official_methods_recalculated"] = cross_dataset()
    for path in (DEST / "figures").glob("*.png"):
        assert plt.imread(path).ndim == 3
    for path in (DEST / "figures").glob("*.pdf"):
        assert path.read_bytes().startswith(b"%PDF-")
    for path in RESULT.glob("*.csv"):
        assert len(pd.read_csv(path)) > 0
    report["output_sha256"] = {p.relative_to(DEST).as_posix(): digest(p)
                               for folder in (RESULT, CONF, DEST / "figures") for p in sorted(folder.iterdir())}
    write_json(DEST / "verification.json", report)
    print(report["folds"])


if __name__ == "__main__":
    main()
