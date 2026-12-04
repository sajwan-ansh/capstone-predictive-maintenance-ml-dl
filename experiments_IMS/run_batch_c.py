"""Run frozen IMS Batch C interventions. No estimator is fitted."""
import importlib.util
from unittest.mock import patch

import numpy as np
import pandas as pd
from xgboost import DMatrix

from evaluate_ims import ABS_TOL, REL_TOL, OUTER, csv, grouped, verify_saved
from prepare_ims import verify as verify_preprocessing
from train_ims import (DATA, EXP, GRIDS, MODELS, ROOT, RUNS, SEEDS, digest, load,
                       predict, read_json, reload_model, starts, write_json)

DEST = EXP / "batch_c"
RESULT = DEST / "results"
CONF = DEST / "configuration"
PROCESSED = ROOT / "processed_IMS"
PERTURB = (42, 43, 44, 45, 46)
NOISE = (0, .05, .10, .20, .30)
MISSING = (0, 1, 3, 5)
HISTORY = (1, 3, 5, 7)
KEY = ["experiment", "bearing", "timestamp"]
SCENARIO = ["scope", "experiment", "method", "training_seed", "scenario", "level", "perturbation_seed", "feature"]


def freeze_plan():
    source = [PROCESSED / name for name in ("channel_features.csv", "rul_targets.csv", "verification.json")]
    source.extend(OUTER / f"{run}_predictions.csv" for run in RUNS)
    source.extend(EXP / "configuration" / f"{run}_freeze.json" for run in RUNS)
    source.extend(DATA / f"test_{run}" / "outer_refit" / "preprocessing.json" for run in RUNS)
    payload = dict(primary_seed=42, training_seeds=SEEDS, perturbation_seeds=PERTURB,
                   gaussian_sd=NOISE, missing_feature_counts=MISSING, history=HISTORY,
                   stages="Late <= 1/3, intermediate <= 2/3, otherwise early, by actual RUL / documented duration",
                   gaussian="One draw per unique normalized snapshot and feature, shared across levels and families",
                   missing="Nested fold-local random feature permutation, normalized zero",
                   history_padding="Repeat the oldest retained snapshot on the left",
                   attribution="Outer-refit model on its two grouped development runs; within-bearing circular shift, across all lags",
                   shap="Exact native XGB contributions on up to 256 windows per development trajectory, seed 42",
                   outage="Set 1 only: retain one observed axis per bearing, freeze preprocessing, both channel positions separately",
                   sha256={p.relative_to(ROOT).as_posix(): digest(p) for p in source})
    path = CONF / "plan.json"
    if path.exists():
        import json
        assert read_json(path) == json.loads(json.dumps(payload)), "Frozen plan differs"
    else:
        write_json(path, payload)


def partition(run, role, source):
    folder = DATA / f"test_{run}" / "outer_refit"
    arrays, meta = load(folder, role)
    prep = read_json(folder / "preprocessing.json")
    with np.load(folder / f"{role}.npz", allow_pickle=False) as archive:
        timestamps = archive["window_timestamps"]
    repeated = pd.MultiIndex.from_arrays([
        meta.experiment.repeat(7), meta.bearing.repeat(7),
        pd.to_datetime(timestamps.ravel(), unit="s")], names=KEY)
    keys = repeated.unique().sort_values()
    windows = keys.get_indexer(repeated).reshape(-1, 7)
    features = prep["feature_names"]
    raw = source.loc[keys, features].to_numpy()
    values = ((raw - prep["means"]) / prep["scales"]).astype(np.float32)
    np.testing.assert_array_equal(values[windows], arrays["X_seq"])
    groups = list(keys.to_frame(index=False).groupby(KEY[:2]).indices.values())
    return arrays, meta, prep, keys, groups, values, windows


def run_fold(run, source, channels):
    arrays, meta, prep, keys, groups, values, windows = partition(run, "test", source)
    fit, fit_meta, _, _, fit_groups, fit_values, fit_windows = partition(run, "fit", source)
    features = prep["feature_names"]
    folder = MODELS / run
    baseline = read_json(folder / "baselines.json")
    saved = pd.read_csv(OUTER / f"{run}_predictions.csv", float_precision="round_trip")
    archive, index, metrics, masks, shap, residuals = {}, [], [], [], [], []
    duration = (source.loc[pd.MultiIndex.from_frame(meta[KEY]), "documented_endpoint"].reset_index(drop=True)
                - meta.experiment.map(starts())).dt.total_seconds() / 3600
    meta = meta.assign(actual_hours=arrays["y_hours"], relative_rul=arrays["y_hours"] / duration)
    meta["stage"] = pd.cut(meta.relative_rul, [-np.inf, 1/3, 2/3, np.inf],
                           labels=["late", "intermediate", "early"]).astype(str)
    fit_meta = fit_meta.assign(actual_hours=fit["y_hours"])
    csv(meta, RESULT / f"{run}_test_samples.csv")
    csv(fit_meta, RESULT / f"{run}_development_samples.csv")

    def inputs(sequence):
        sequence = np.ascontiguousarray(sequence)
        return {"X_seq": sequence, "X_flat": sequence.reshape(len(sequence), -1)}

    def record(scope, family, seed, scenario, level, perturb, feature, estimate, clean):
        sample = meta if scope == "test" else fit_meta
        error = estimate - sample.actual_hours.to_numpy()
        rows = sample.assign(prediction_hours=estimate, error_hours=error,
                             penalty=np.where(error > 0, 2 * error, -error) / baseline["median"])
        key = f"p{len(index):04}"
        archive[key] = estimate
        fields = dict(zip(SCENARIO, [scope, run, family, seed, scenario, level, perturb, feature]))
        index.append(dict(**fields, array=key, n=len(sample)))
        strata = [("experiment", "all", rows)]
        if scope == "test":
            strata.extend(("bearing", str(b), part) for b, part in rows.groupby("bearing"))
        for stratum, subgroup, part in strata:
            measured = grouped(part.assign(group=1), ["group"]).drop(columns="group").iloc[0].to_dict()
            delta = np.abs(estimate - clean)
            metrics.append(dict(**fields, stratum=stratum, subgroup=subgroup, **measured,
                                mean_absolute_prediction_change_hours=delta[part.index].mean()))
        if scope == "test" and scenario == "clean" and seed == 42:
            residuals.append(rows.assign(method=family))

    def predict_all(conditions, scope, models, clean):
        for scenario, level, perturb, feature, sequence in conditions:
            transformed = inputs(sequence)
            for (family, seed), (model, info) in models.items():
                original = clean[family, seed]
                estimate = predict(family, model, transformed, info)
                if (scenario, level) in [("noise", 0), ("missing", 0), ("history", 7)]:
                    np.testing.assert_allclose(estimate, original, rtol=REL_TOL, atol=ABS_TOL)
                record(scope, family, seed, scenario, level, perturb, feature, estimate, original)

    def robustness():
        for seed in PERTURB:
            rng = np.random.default_rng(seed)
            noise = rng.standard_normal(values.shape).astype(np.float32)
            for level in NOISE:
                yield "noise", level, seed, "-", (values + level * noise)[windows]
            order = np.random.default_rng(seed).permutation(len(features))
            for count in MISSING:
                masked = values.copy()
                masked[:, order[:count]] = 0
                masks.append(dict(experiment=run, perturbation_seed=seed, count=count,
                                  indices="|".join(map(str, order[:count])),
                                  features="|".join(features[i] for i in order[:count])))
                yield "missing", count, seed, "-", masked[windows]
        for count in HISTORY:
            positions = np.maximum(np.arange(7), 7 - count)
            yield "history", count, 0, "-", arrays["X_seq"][:, positions]
        for i, feature in enumerate(features):
            masked = values.copy()
            masked[:, i] = 0
            yield "vulnerability", 1, 0, feature, masked[windows]
        if run == "set1":
            by_axis = channels.loc[channels.experiment.eq(run)].sort_values("channel")
            by_axis = by_axis.assign(axis=by_axis.groupby(KEY).cumcount())
            assert by_axis.groupby(KEY).size().eq(2).all()
            normalized = []
            for retained in (0, 1):
                raw = by_axis[by_axis.axis.eq(retained)].set_index(KEY).loc[keys, features].to_numpy()
                normalized.append(((raw - prep["means"]) / prep["scales"]).astype(np.float32))
            np.testing.assert_allclose((normalized[0]+normalized[1])/2, values, rtol=2e-5, atol=2e-5)
            for retained, remaining in enumerate(normalized, 1):
                yield "axis_outage", retained, 0, "-", remaining[windows]

    def attribution():
        for seed in PERTURB:
            rng = np.random.default_rng(seed)
            offsets = [rng.integers(1, len(group)) for group in fit_groups]
            for i, feature in enumerate(features):
                shifted = fit_values.copy()
                for group, offset in zip(fit_groups, offsets):
                    shifted[group, i] = np.roll(fit_values[group, i], offset)
                yield "shift", 1, seed, feature, shifted[fit_windows]

    models = {}
    test_clean, fit_clean = {}, {}
    for family in GRIDS:
        for seed in SEEDS:
            info = read_json(folder / f"{family}_{seed}.json")
            model = reload_model(info)
            models[family, seed] = model, info
            original = predict(family, model, arrays, info)
            reference = saved[saved.method.eq(family) & saved.seed.eq(seed)].prediction_hours
            np.testing.assert_allclose(original, reference, rtol=REL_TOL, atol=ABS_TOL)
            test_clean[family, seed] = original
            record("test", family, seed, "clean", 0, 0, "-", original, original)
            if seed == 42:
                original = predict(family, model, fit, info)
                fit_clean[family, seed] = original
                record("development", family, seed, "clean", 0, 0, "-", original, original)
    predict_all(robustness(), "test", models, test_clean)
    primary = {key: value for key, value in models.items() if key[1] == 42}
    predict_all(attribution(), "development", primary, fit_clean)

    model, _ = models["XGB", 42]
    generator = np.random.default_rng(42)
    booster = model.get_booster()
    for (experiment, bearing), part in fit_meta.groupby(KEY[:2]):
        indices = np.sort(generator.choice(part.index, min(256, len(part)), replace=False))
        matrix = DMatrix(fit["X_flat"][indices])
        contributions = booster.predict(matrix, pred_contribs=True)
        margin = booster.predict(matrix, output_margin=True)
        np.testing.assert_allclose(contributions.sum(axis=1), margin, rtol=2e-5, atol=2e-4)
        by_feature = contributions[:, :-1].reshape(-1, 7, len(features)).sum(axis=1)
        np.testing.assert_allclose(by_feature.sum(axis=1) + contributions[:, -1], margin,
                                   rtol=2e-5, atol=2e-4)
        rows = fit_meta.loc[indices, KEY].copy()
        rows[features] = by_feature
        shap.append(rows.assign(outer_fold=run, raw_margin=margin, base=contributions[:, -1]))
    csv(pd.concat(shap), RESULT / f"{run}_treeshap_samples.csv")
    residual = pd.concat(residuals, ignore_index=True)
    for method in ("Mean", "Median", "Age"):
        part = saved[saved.method.eq(method) & saved.seed.eq(42)].reset_index(drop=True)
        assert len(part) == len(meta)
        residual = pd.concat([residual, meta.assign(method=method, prediction_hours=part.prediction_hours,
                              error_hours=part.error_hours, penalty=part.penalty)], ignore_index=True)
    csv(residual, RESULT / f"{run}_residuals.csv")
    csv(pd.DataFrame(index), RESULT / f"{run}_prediction_index.csv")
    csv(pd.DataFrame(metrics), RESULT / f"{run}_metrics.csv")
    csv(pd.DataFrame(masks), CONF / f"{run}_feature_masks.csv")
    with (RESULT / f"{run}_predictions.tmp").open("wb") as stream:
        np.savez_compressed(stream, **archive)
    (RESULT / f"{run}_predictions.tmp").replace(RESULT / f"{run}_predictions.npz")
    write_json(CONF / f"{run}_complete.json", {
        p.relative_to(DEST).as_posix(): digest(p) for p in
        [*RESULT.glob(f"{run}_*"), CONF / f"{run}_feature_masks.csv"]})
    print(f"{run}: {len(index)} frozen prediction vectors", flush=True)


def main():
    for folder in (RESULT, CONF, DEST / "figures"):
        folder.mkdir(parents=True, exist_ok=True)
    freeze_plan()
    write_json(CONF / "input_verification.json", dict(benchmark=verify_saved(),
               preprocessing=verify_preprocessing(), rf_shap_available=importlib.util.find_spec("shap") is not None))
    source = pd.read_csv(PROCESSED / "rul_targets.csv", parse_dates=["timestamp", "documented_endpoint"],
                         float_precision="round_trip").set_index(KEY).sort_index()
    channels = pd.read_csv(PROCESSED / "channel_features.csv", parse_dates=["timestamp"],
                           float_precision="round_trip")
    for run in RUNS:
        completion = CONF / f"{run}_complete.json"
        if completion.exists():
            assert all(digest(DEST / p) == h for p, h in read_json(completion).items())
            continue
        run_fold(run, source, channels)


if __name__ == "__main__":
    main()
