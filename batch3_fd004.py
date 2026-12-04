"""FD004 Batch 3 experiments. Run with Anaconda base Python -B."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "processed_FD004"
PRIOR = ROOT / "experiments_FD004"
OUT = PRIOR / "batch3"
RESULTS = OUT / "results"
FIGURES = OUT / "figures"
CONFIG = OUT / "configuration"
NOTEBOOK = ROOT / "04_FD004_Model_Development.ipynb"
RECURRENT_DEFAULT = ROOT / ".venv_fd004_dl" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
RECURRENT = Path(os.environ.get("FD004_RECURRENT_PYTHON", RECURRENT_DEFAULT)).resolve()
NAMES = ["Mean baseline", "Median baseline", "Age baseline", "Random Forest", "XGBoost", "LSTM", "GRU"]
MODELS = NAMES[3:]
SEEDS = [42, 43, 44, 45, 46]
COLORS = dict(zip(NAMES, ["#666666", "#996633", "#89963b", "#0072b2", "#d55e00", "#009e73", "#cc79a7"]))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_csv(name, data):
    destination = RESULTS / (name + ".csv")
    pending = destination.with_suffix(".tmp")
    pd.DataFrame(data).to_csv(pending, index=False)
    pending.replace(destination)


def save(fig, name):
    fig.savefig(FIGURES / (name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def notebook_definitions():
    book = nbformat.read(NOTEBOOK, as_version=4)
    return book, [ast.parse(book.cells[i].source) for i in (27, 28, 29, 43)]


def freeze():
    if (CONFIG / "frozen_models.json").exists():
        freeze = read_json(CONFIG / "frozen_models.json")
        for record in freeze["models"].values():
            assert digest(ROOT / record["path"]) == record["sha256"]
        return freeze
    scores = []
    manifest = {}
    for label, file in (("Mean baseline", "baseline_parameters.json"), ("Median baseline", "baseline_parameters.json"),
                        ("Age baseline", "baseline_parameters.json"), ("Random Forest", "random_forest.joblib"),
                        ("XGBoost", "xgboost.ubj")):
        path = PRIOR / ("configuration" if label.endswith("baseline") else "models") / file
        manifest[label] = {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)}
    curves = []
    for label in ("LSTM", "GRU"):
        key = label.lower()
        candidates = []
        for location, rate in [(PRIOR, .001), (OUT / "sensitivity", .0003)]:
            settings = read_json(location / f"configuration/{key}_settings.json")
            assert settings["checkpoint_verified"] and settings["learning_rate"] == rate
            path = location / f"models/{key}_best.pt"
            history = pd.read_csv(location / f"results/{key}_training_history.csv")
            curves.append(history.assign(Model=label, Learning_Rate=rate))
            row = {"Model": label, "Learning_Rate": rate,
                   "Validation_RMSE": settings["best_validation_rmse_gpu"], "Best_Epoch": settings["best_epoch"],
                   "Epochs_Run": settings["epochs_run"], "Checkpoint": path.relative_to(ROOT).as_posix(),
                   "Fit_MSE_Best_Epoch": float(history.loc[history.Epoch.eq(settings["best_epoch"]), "Training_MSE"].iloc[0]),
                   "Fit_MSE_Last_Epoch": float(history.Training_MSE.iloc[-1]),
                   "Validation_RMSE_Last_Epoch": float(history.Validation_RMSE.iloc[-1])}
            candidates.append(row)
        chosen = min(candidates, key=lambda row: row["Validation_RMSE"])
        for row in candidates:
            scores.append(dict(row, Selected=row is chosen))
        manifest[label] = {"path": chosen["Checkpoint"], "sha256": digest(ROOT / chosen["Checkpoint"]),
                           "learning_rate": chosen["Learning_Rate"], "best_epoch": chosen["Best_Epoch"]}
    write_csv("learning_rate_selection", scores)
    write_csv("recurrent_sensitivity_histories", pd.concat(curves, ignore_index=True))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, model in zip(axes, ("LSTM", "GRU")):
        for hist in curves:
            if hist.Model.iloc[0] == model:
                ax.plot(hist.Epoch, hist.Validation_RMSE, marker=".", label=f'Adam {hist.Learning_Rate.iloc[0]:g}')
        ax.set(title=model, xlabel="Epoch", ylabel="Validation RMSE (cycles)")
        ax.legend()
    save(fig, "learning_rate_sensitivity")
    frozen = {"selection": "Lowest clipped validation RMSE per recurrent architecture. Original candidate wins exact ties.",
              "validation_only": True, "models": manifest, "robustness_seeds": SEEDS,
              "noise_sd": [0, .05, .10, .20, .30], "missing_channel_counts": [1, 3, 5],
              "history_lengths": [5, 10, 15, 20, 30], "bootstrap_seed": 42, "bootstrap_resamples": 5000}
    write_json(CONFIG / "frozen_models.json", frozen)
    print("Step 23 complete. Model files and hashes frozen before benchmark loading.", flush=True)
    return frozen


def recurrent_worker(manifest_path):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("The verified recurrent environment must expose CUDA.")
    device = "cuda:0"
    _, trees = notebook_definitions()
    node, = [node for node in trees[-1].body if isinstance(node, ast.ClassDef) and node.name == "RecurrentRUL"]
    namespace = {"torch": torch, "nn": nn}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
    frozen = read_json(Path(manifest_path))
    models = {}
    for name in ("LSTM", "GRU"):
        cp = torch.load(ROOT / frozen["models"][name]["path"], map_location="cpu", weights_only=True)
        model = namespace["RecurrentRUL"](name, cp["config"])
        model.load_state_dict(cp["state_dict"])
        models[name] = model.to(device).eval()
    print("ready", flush=True)
    for line in sys.stdin:
        array_path, prediction_path = json.loads(line)
        inputs = torch.from_numpy(np.load(array_path)).to(device)
        with torch.inference_mode():
            pred = {name: torch.cat([model(chunk) for chunk in inputs.split(512)]).cpu().numpy()
                    for name, model in models.items()}
        np.savez(prediction_path, **pred)
        print("done", flush=True)


def sensitivity():
    if Path(sys.executable).resolve() != RECURRENT.resolve():
        raise RuntimeError(f"Launch sensitivity training with {RECURRENT}.")
    if (CONFIG / "frozen_models.json").exists():
        raise RuntimeError("The selected models are already frozen. Preserve the completed sensitivity runs.")
    if Path.cwd() != ROOT:
        raise RuntimeError("Launch sensitivity training from the project root.")
    for subdirectory in ("models", "results", "figures", "configuration"):
        (OUT / "sensitivity" / subdirectory).mkdir(exist_ok=True, parents=True)
    book = nbformat.read(NOTEBOOK, as_version=4)
    namespace = {}
    for index in (2, 3, 27, 28, 29):
        exec(book.cells[index].source, namespace)
    source = book.cells[43].source.split('if os.environ.get("FD004_FINALIZE_SAVED_LSTM")')[0]
    source = source.replace('experiment_dl = project / "experiments_FD004"',
                            'experiment_dl = project / "experiments_FD004/batch3/sensitivity"')
    exec(source, namespace)
    namespace["batch2_config"]["learning_rate"] = .0003
    for name in ("LSTM", "GRU"):
        if not (OUT / "sensitivity" / "results" / f"{name.lower()}_validation_metrics.csv").exists():
            namespace["train_recurrent"](name)


class Predictor:
    def __init__(self, frozen, temporary):
        records = frozen["models"]
        self.forest = joblib.load(ROOT / records["Random Forest"]["path"])
        self.forest.n_jobs = 2
        self.boost = xgb.Booster(params={"device": "cpu", "nthread": 2},
                                 model_file=ROOT / records["XGBoost"]["path"])
        self.baseline = read_json(ROOT / records["Age baseline"]["path"])
        self.array_path = Path(temporary) / "inputs.npy"
        self.prediction_path = Path(temporary) / "predictions.npz"
        self.server = subprocess.Popen([str(RECURRENT), "-B", __file__, "worker", str(CONFIG / "frozen_models.json")],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        if self.server.stdout.readline().strip() != "ready":
            raise RuntimeError("Recurrent prediction worker failed to start.")

    def close(self):
        self.server.stdin.close()
        if self.server.wait(timeout=30):
            raise RuntimeError("Recurrent prediction worker exited unsuccessfully.")

    def predict(self, windows, cycles=None):
        flat = np.ascontiguousarray(windows.reshape(len(windows), 510), dtype=np.float32)
        np.save(self.array_path, windows)
        self.server.stdin.write(json.dumps([str(self.array_path), str(self.prediction_path)]) + "\n")
        self.server.stdin.flush()
        with threadpool_limits(limits=2):
            predictions = {"Random Forest": self.forest.predict(flat), "XGBoost": self.boost.inplace_predict(flat)}
        if self.server.stdout.readline().strip() != "done":
            raise RuntimeError("Recurrent prediction worker failed.")
        with np.load(self.prediction_path) as output:
            predictions.update({name: output[name] for name in output.files})
        if cycles is not None:
            level = self.baseline["age_rul_by_cycle"]
            predictions.update({"Mean baseline": np.full(len(windows), self.baseline["mean_rul"]),
                                "Median baseline": np.full(len(windows), self.baseline["median_rul"]),
                                "Age baseline": np.array([level.get(str(c), 0) for c in cycles])})
        return {name: np.maximum(np.asarray(value, dtype=np.float64), 0) for name, value in predictions.items()}


def metrics(actual, prediction):
    if not len(actual):
        return {"N": 0}
    error = prediction - actual
    result = evaluate_predictions(actual, prediction)
    return {"N": len(actual), "RMSE": result["RMSE"], "MAE": result["MAE"],
            "R2": result["R2"] if len(actual) > 1 else np.nan, "NASA_Score": result["NASA_Score"],
            "Mean_NASA_Score": result["Mean_NASA_Score"], "Bias": result["Mean_Error"],
            "Overestimation_Pct": result["Overestimation_Percentage"],
            "Max_Overestimation": max(0., float(error.max()))}


def benchmark(predictor, windows, actual, metadata):
    predictions = predictor.predict(windows, metadata.cycle)
    table = metadata.assign(Actual_RUL=actual)
    seeds = np.random.default_rng(42).integers(0, len(actual), size=(5000, len(actual)))
    rows = []
    bootstrap = {}
    for name in NAMES:
        pred = predictions[name]
        table[name] = pred
        error = (pred - actual)[seeds]
        rmse = np.sqrt(np.mean(error**2, axis=1))
        mae = np.mean(np.abs(error), axis=1)
        bootstrap[name] = (rmse, mae)
        rmse_ci = np.quantile(rmse, [.025, .975])
        mae_ci = np.quantile(mae, [.025, .975])
        rows.append(dict(Model=name, **metrics(actual, pred), RMSE_CI_Low=rmse_ci[0], RMSE_CI_High=rmse_ci[1],
                         MAE_CI_Low=mae_ci[0], MAE_CI_High=mae_ci[1]))
    write_csv("official_terminal_predictions", table)
    comparison = pd.DataFrame(rows).sort_values("RMSE")
    write_csv("official_benchmark_comparison", comparison)
    contrasts = []
    for left in MODELS:
        for right in MODELS:
            if MODELS.index(left) >= MODELS.index(right):
                continue
            rmse, mae = [np.quantile(a-b, [.025, .975]) for a, b in zip(bootstrap[left], bootstrap[right])]
            contrasts.append(dict(Model_A=left, Model_B=right, RMSE_Delta_Low=rmse[0], RMSE_Delta_High=rmse[1],
                                  MAE_Delta_Low=mae[0], MAE_Delta_High=mae[1]))
    write_csv("paired_bootstrap_model_differences", contrasts)
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.5), layout="constrained", sharex=True, sharey=True)
    top = max(actual.max(), *(p.max() for p in predictions.values()))
    for ax, name in zip(axes.flat, NAMES):
        ax.scatter(actual, predictions[name], color=COLORS[name], s=10, alpha=.65, linewidths=0)
        ax.plot([0, top], [0, top], "--", color="0.3", lw=1)
        ax.set_title(name)
    axes.flat[-1].axis("off")
    fig.supxlabel("Actual RUL (cycles)")
    fig.supylabel("Predicted RUL (cycles)")
    save(fig, "official_actual_vs_predicted")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, key in zip(axes, ("RMSE", "MAE", "NASA_Score")):
        order = comparison.sort_values(key, ascending=False)
        ax.barh(order.Model, order[key], color=[COLORS[name] for name in order.Model])
        if key == "NASA_Score":
            ax.set_xscale("log")
            ax.set_xlabel("NASA score (log scale)")
        else:
            value = order[key].to_numpy()
            bounds = order[[key+"_CI_Low", key+"_CI_High"]].to_numpy().T
            ax.errorbar(value, order.Model, xerr=np.maximum(0, np.array([value-bounds[0], bounds[1]-value])),
                        fmt="none", ecolor="0.2", capsize=2)
            ax.set_xlabel(f"{key} (cycles)")
    save(fig, "official_model_comparison")
    print("Step 24 complete. Official predictions and paired bootstrap intervals saved.", flush=True)
    return predictions


def repad(observed):
    suffix = observed[-30:]
    return np.concatenate([np.repeat(suffix[:1], 30-len(suffix), axis=0), suffix])


def robust_row(kind, severity, seed, name, actual, prediction, clean):
    result = metrics(actual, prediction)
    baseline = metrics(actual, clean)
    return dict(Experiment=kind, Severity=severity, Seed=seed, Model=name, **result,
                **{f"{key}_Change_Pct": 100 * (result[key] / baseline[key] - 1)
                   for key in ("RMSE", "MAE", "NASA_Score")})


def robustness_plot(data, name, xlabel):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    for ax, key in zip(axes, ("RMSE", "MAE", "NASA_Score")):
        for model in MODELS:
            group = data[data.Model.eq(model)].groupby("Severity")[key]
            mean, sd = group.mean(), group.std().fillna(0)
            ax.plot(mean.index, mean, marker="o", color=COLORS[model], label=model)
            ax.fill_between(mean.index, mean-sd, mean+sd, alpha=.12, color=COLORS[model])
        ax.set(xlabel=xlabel, ylabel=key if key == "NASA_Score" else f"{key} (cycles)")
        ax.ticklabel_format(style="sci", axis="y", scilimits=(-2, 4))
    axes[0].legend(fontsize=8)
    save(fig, name)


def robustness(predictor, windows, actual, metadata, clean, sensors):
    lengths = metadata.observed_length.to_numpy()
    assert (lengths < 30).sum() == 11
    observed = [row[-int(length):] for row, length in zip(windows, lengths)]
    np.testing.assert_array_equal(np.stack([repad(row) for row in observed]), windows)
    noise, missing = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        draws = [rng.standard_normal(row.shape, dtype=np.float32) for row in observed]
        for level in (0, .05, .10, .20, .30):
            predictions = clean if level == 0 else predictor.predict(np.stack(
                [repad(row + np.float32(level)*draw) for row, draw in zip(observed, draws)]))
            noise.extend(robust_row("Gaussian noise", level, seed, name, actual, predictions[name], clean[name])
                         for name in MODELS)
    write_csv("sensor_noise_repetitions", noise)
    noise_table = pd.DataFrame(noise)
    summarize_robustness("sensor_noise", noise_table)
    robustness_plot(noise_table, "sensor_noise_robustness", "Gaussian noise SD (normalized units)")
    print("Step 25 complete.", flush=True)

    masks = []
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(len(sensors))
        for count in (0, 1, 3, 5):
            channels = order[:count]
            changed = windows.copy()
            changed[:, :, channels] = 0
            predictions = clean if count == 0 else predictor.predict(changed)
            masks.append({"Seed": seed, "Count": count, "Channels": "|".join(sensors[i] for i in channels)})
            missing.extend(robust_row("Missing channels", count, seed, name, actual, predictions[name], clean[name])
                           for name in MODELS)
    write_csv("missing_sensor_masks", masks)
    write_csv("missing_sensor_repetitions", missing)
    missing_table = pd.DataFrame(missing)
    summarize_robustness("missing_sensor", missing_table)
    robustness_plot(missing_table, "missing_sensor_robustness", "Number of imputed sensor channels")
    print("Step 26 complete.", flush=True)
    return observed


def summarize_robustness(key, frame):
    columns = ["RMSE", "MAE", "NASA_Score", "RMSE_Change_Pct", "MAE_Change_Pct", "NASA_Score_Change_Pct"]
    summary = frame.groupby(["Model", "Severity"])[columns].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    write_csv(key + "_summary", summary.reset_index())


def histories_and_ranges(predictor, observed, actual, metadata, clean):
    rows = []
    for length in (5, 10, 15, 20, 30):
        prediction = clean if length == 30 else predictor.predict(np.stack([repad(row[-length:]) for row in observed]))
        for name in MODELS:
            for subgroup, mask in [("All engines", np.ones(len(actual), dtype=bool)),
                                   ("At least 30 cycles", metadata.observed_length.to_numpy() >= 30),
                                   ("Naturally short", metadata.observed_length.to_numpy() < 30)]:
                rows.append(dict(Model=name, History_Cap=length, Group=subgroup,
                                 **metrics(actual[mask], prediction[name][mask])))
    write_csv("limited_history_performance", rows)
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, subgroup in zip(axes, ("At least 30 cycles", "Naturally short")):
        for name in MODELS:
            subset = frame[frame.Model.eq(name) & frame.Group.eq(subgroup)]
            ax.plot(subset.History_Cap, subset.RMSE, marker="o", label=name, color=COLORS[name])
        ax.set(title=subgroup, xlabel="History cap (cycles)", ylabel="RMSE (cycles)")
    axes[0].legend(fontsize=8)
    save(fig, "limited_history_comparison")

    ruls = pd.cut(actual, [-np.inf, 50, 100, 150, np.inf],
                  labels=["0–50", ">50–100", ">100–150", ">150"])
    ranges, extremes, contributions = [], [], []
    for name in NAMES:
        pred = clean[name]
        error = pred - actual
        penalty = np.expm1(np.where(error > 0, error / 10, -error / 13))
        for label in ruls.categories:
            mask = ruls == label
            ranges.append(dict(Model=name, RUL_Range=label, **metrics(actual[mask], pred[mask]),
                               NASA_Penalty_Share=penalty[mask].sum()/penalty.sum()))
        short = metadata.observed_length.to_numpy() < 30
        contributions.append(dict(Model=name, Group="Naturally short", **metrics(actual[short], pred[short])))
        rank_abs = pd.Series(np.abs(error)).rank(ascending=False, method="first").astype(int)
        rank_nasa = pd.Series(penalty).rank(ascending=False, method="first").astype(int)
        for i in range(len(actual)):
            extremes.append(dict(Model=name, Engine=int(metadata.engine_id.iloc[i]), Cycle=int(metadata.cycle.iloc[i]),
                                 Natural_History=int(metadata.observed_length.iloc[i]), RUL_Range=ruls[i],
                                 Actual_RUL=actual[i], Predicted_RUL=pred[i], Error=error[i], NASA_Penalty=penalty[i],
                                 NASA_Share=penalty[i]/penalty.sum(), Absolute_Error_Rank=rank_abs[i],
                                 NASA_Penalty_Rank=rank_nasa[i]))
    write_csv("rul_range_performance", ranges)
    write_csv("naturally_short_engines", contributions)
    extreme_frame = pd.DataFrame(extremes)
    write_csv("engine_error_and_nasa_contributions", extreme_frame)
    write_csv("extreme_errors_top10", extreme_frame[(extreme_frame.Absolute_Error_Rank <= 10) |
                                                   (extreme_frame.NASA_Penalty_Rank <= 10)]
              .sort_values(["Model", "NASA_Penalty_Rank"]))
    table = pd.DataFrame(ranges)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, key in zip(axes, ("RMSE", "NASA_Penalty_Share")):
        for name in NAMES:
            subset = table[table.Model.eq(name)]
            ax.plot(subset.RUL_Range, subset[key], marker="o", label=name, color=COLORS[name])
        ax.set(xlabel="True terminal RUL range (cycles)", ylabel=key.replace("_", " "))
    axes[0].legend(fontsize=7, ncol=2)
    save(fig, "rul_range_comparison")
    print("Step 27 complete.", flush=True)


def validation_windows_for_channel(windows, meta, channel, rng):
    changed = windows.copy()
    for indices in meta.groupby("engine_id", sort=False).indices.values():
        cycle = meta.cycle.to_numpy()[indices]
        order = np.argsort(cycle)
        indices = indices[order]
        assert np.array_equal(cycle[order], np.arange(1, len(indices)+1))
        trajectory = windows[indices, -1, channel]
        shift = int(rng.integers(1, len(trajectory)))
        shifted = np.roll(trajectory, shift)
        window_indices = np.maximum(np.arange(len(indices))[:, None] + np.arange(-29, 1), 0)
        np.testing.assert_array_equal(trajectory[window_indices], windows[indices, :, channel])
        changed[indices, :, channel] = shifted[window_indices]
    return changed


def explainability(predictor, sensors, official_windows, official_actual, official_clean):
    wx = np.load(PROCESSED / "arrays/X_val.npy", mmap_mode="r")
    y = np.load(PROCESSED / "arrays/y_val.npy")
    meta = pd.read_csv(PROCESSED / "metadata/metadata_val.csv")
    clean = predictor.predict(wx)
    clean_scores = {name: metrics(y, clean[name]) for name in MODELS}
    rows = []
    for channel, sensor in enumerate(sensors):
        for seed in SEEDS[:3]:
            shifted = validation_windows_for_channel(wx, meta, channel, np.random.default_rng(seed))
            altered = predictor.predict(shifted)
            for name in MODELS:
                value = metrics(y, altered[name])
                rows.append(dict(Model=name, Sensor=sensor, Seed=seed, N=len(y),
                                 Mean_Absolute_Prediction_Change=np.mean(np.abs(altered[name]-clean[name])),
                                 RMSE=value["RMSE"], MAE=value["MAE"], NASA_Score=value["NASA_Score"],
                                 Delta_RMSE=value["RMSE"]-clean_scores[name]["RMSE"],
                                 Delta_MAE=value["MAE"]-clean_scores[name]["MAE"]))
    write_csv("sensor_importance_repetitions", rows)
    summary = pd.DataFrame(rows).groupby(["Model", "Sensor"], as_index=False)[
        ["Mean_Absolute_Prediction_Change", "Delta_RMSE", "Delta_MAE"]].mean()
    summary["RMSE_Importance_Rank"] = summary.groupby("Model").Delta_RMSE.rank(method="min", ascending=False).astype(int)
    summary["Sensitivity_Rank"] = summary.groupby("Model").Mean_Absolute_Prediction_Change.rank(method="min", ascending=False).astype(int)
    write_csv("sensor_importance_comparison", summary.sort_values(["Model", "RMSE_Importance_Rank"]))
    rankings = summary.pivot(index="Sensor", columns="Model", values="RMSE_Importance_Rank").reindex(columns=MODELS)
    write_csv("sensor_rank_agreement_spearman", rankings.corr(method="spearman").reset_index())

    vulnerability = []
    for channel, sensor in enumerate(sensors):
        altered = official_windows.copy()
        altered[:, :, channel] = 0
        pred = predictor.predict(altered)
        for name in MODELS:
            vulnerability.append(dict(Model=name, Sensor=sensor, Official_Zero_Impute_Delta_RMSE=
                                      metrics(official_actual, pred[name])["RMSE"] -
                                      metrics(official_actual, official_clean[name])["RMSE"]))
    association = summary.merge(pd.DataFrame(vulnerability), on=["Model", "Sensor"])
    write_csv("sensor_importance_vs_vulnerability", association)
    write_csv("sensor_vulnerability_spearman", [
        {"Model": name, "Channels": len(group), "Spearman_Rho": spearmanr(
             group.Delta_RMSE, group.Official_Zero_Impute_Delta_RMSE).statistic}
        for name, group in association.groupby("Model")
    ])
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for ax, key, title in zip(axes, ("Delta_RMSE", "Mean_Absolute_Prediction_Change"),
                              ("Change in validation RMSE", "Absolute change in predicted RUL")):
        frame = summary.pivot(index="Sensor", columns="Model", values=key).reindex(index=sensors, columns=MODELS)
        image = ax.imshow(frame, cmap="coolwarm" if key == "Delta_RMSE" else "viridis", aspect="auto")
        ax.set(xticks=range(4), xticklabels=MODELS, yticks=range(len(sensors)), yticklabels=sensors, title=title)
        ax.tick_params(axis="x", labelrotation=25)
        fig.colorbar(image, ax=ax, label="Cycles")
    save(fig, "sensor_importance_comparison")

    ids = np.sort(np.random.default_rng(42).choice(len(wx), 256, replace=False))
    flat = wx[ids].reshape(len(ids), 510)
    contributions = predictor.boost.predict(xgb.DMatrix(flat, nthread=2), pred_contribs=True, approx_contribs=False)
    np.testing.assert_allclose(contributions.sum(axis=1), predictor.boost.inplace_predict(flat), rtol=1e-4, atol=.002)
    grouped = contributions[:, :-1].reshape(len(ids), 30, 17).sum(axis=1)
    shap = pd.DataFrame({"Sensor": sensors, "Mean_Absolute_Grouped_TreeSHAP": np.abs(grouped).mean(axis=0),
                         "Validation_Windows": len(ids)}).sort_values("Mean_Absolute_Grouped_TreeSHAP", ascending=False)
    write_csv("xgboost_sensor_treeshap", shap)
    write_csv("xgboost_treeshap_validation_sample", meta.iloc[ids][["engine_id", "cycle"]].assign(Validation_Row=ids))
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.barh(shap.Sensor.iloc[::-1], shap.Mean_Absolute_Grouped_TreeSHAP.iloc[::-1], color=COLORS["XGBoost"])
    ax.set(xlabel="Mean absolute summed TreeSHAP contribution (cycles)", title="XGBoost validation sample")
    save(fig, "xgboost_sensor_treeshap")
    print("Step 28 complete.", flush=True)


def main():
    global evaluate_predictions, nasa_score
    if sys.version_info[:3] != (3, 13, 5):
        raise RuntimeError("Launch benchmark analysis with Python 3.13.5 and requirements.txt.")
    for directory in (RESULTS, FIGURES, CONFIG):
        directory.mkdir(exist_ok=True, parents=True)
    book, _ = notebook_definitions()
    for i in (27, 28):
        exec(book.cells[i].source, globals())
    frozen = freeze()
    sensors = read_json(PROCESSED / "configuration/selected_sensors.json")
    windows = np.load(PROCESSED / "arrays/X_test_final.npy")
    actual = np.load(PROCESSED / "arrays/y_test_final.npy").astype(np.float64)
    meta = pd.read_csv(PROCESSED / "metadata/metadata_test_final.csv")
    assert windows.shape == (248, 30, 17) and len(actual) == meta.engine_id.nunique() == 248
    np.testing.assert_array_equal(actual[np.argsort(meta.engine_id)], np.loadtxt(Path(os.environ.get("CMAPSS_DATA_PATH", ROOT / "CMAPSSData")) / "RUL_FD004.txt"))
    plt.rcParams.update({"axes.spines.right": False, "axes.spines.top": False, "font.size": 9})
    with tempfile.TemporaryDirectory(dir=OUT) as temporary:
        predictor = Predictor(frozen, temporary)
        try:
            clean = benchmark(predictor, windows, actual, meta)
            observed = robustness(predictor, windows, actual, meta, clean, sensors)
            histories_and_ranges(predictor, observed, actual, meta, clean)
            explainability(predictor, sensors, windows, actual, clean)
        finally:
            predictor.close()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        recurrent_worker(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "sensitivity":
        sensitivity()
    else:
        main()
