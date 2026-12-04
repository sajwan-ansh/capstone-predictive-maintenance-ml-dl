"""Train and freeze IMS nested-group benchmarks before outer evaluation."""
from pathlib import Path
import hashlib
import json
import math
import os
import platform
import random
import sys
from time import perf_counter

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
import torch
from torch import nn
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments_IMS"
DATA = ROOT / "processed_IMS" / "model_ready"
MODELS = EXP / "models"
RESULTS = EXP / "results"
CONFIG = EXP / "configuration"
RUNS = ("set1", "set2", "set3")
SEEDS = (42, 43, 44)
BASE = ("Mean", "Median", "Age")
GRIDS = {
    "RF": [dict(n_estimators=n, max_depth=d, min_samples_leaf=l)
           for n, d, l in [(48, 8, 4), (80, 12, 2), (80, None, 6)]],
    "XGB": [dict(max_depth=d, learning_rate=r, min_child_weight=w)
            for d, r, w in [(3, .05, 3), (5, .05, 3), (5, .10, 6)]],
    "LSTM": [dict(lr=lr) for lr in (.001, .0003)],
    "GRU": [dict(lr=lr) for lr in (.001, .0003)],
}
MAX_EPOCHS, BATCH, HIDDEN, THREADS = 30, 128, 64, 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(THREADS)
torch.use_deterministic_algorithms(True)
PLAN = dict(seeds=list(SEEDS), tuning_seed=42, grids=GRIDS, max_epochs=MAX_EPOCHS,
            batch_size=BATCH, hidden_size=HIDDEN, xgb_round_limit=300,
            xgb_early_stopping_rounds=20, layer_count=1, cpu_threads=THREADS,
            validation_aggregation="equal arithmetic mean of two experiment RMSEs",
            tie_break="first candidate in declared grid",
            final_budget="round-half-up mean of the two best inner budgets",
            target="Batch A uncapped endpoint hours", lower_prediction_clip_hours=0,
            age_tail="zero when all fitting trajectories have shorter age",
            stages="training-target 1/3 and 2/3 quantiles, thresholds in hours")


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(fold, role):
    with np.load(fold / f"{role}.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in ("X_seq", "X_flat", "y_hours")}
    metadata = pd.read_csv(fold / f"{role}_metadata.csv", parse_dates=["timestamp"])
    prep = read_json(fold / "preprocessing.json")
    x, flat, y = (arrays[key] for key in ("X_seq", "X_flat", "y_hours"))
    assert x.shape == (len(y), 7, len(prep["feature_names"]))
    assert np.array_equal(flat, x.reshape(len(y), -1))
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert set(metadata.experiment) == set(prep["partition"][role])
    return arrays, metadata


def model_input(arrays, family):
    return arrays["X_seq" if family in ("LSTM", "GRU") else "X_flat"]


def starts():
    audit = pd.read_csv(ROOT / "processed_IMS" / "recording_audit.csv",
                        usecols=["experiment", "timestamp"])
    return pd.to_datetime(audit.timestamp).groupby(audit.experiment).min()


def age(meta, beginning):
    return ((meta.timestamp - meta.experiment.map(beginning)).dt.total_seconds() / 3600).to_numpy()


def baseline_fit(y, meta):
    first = starts()
    duration = meta.assign(duration=age(meta, first) + y)
    by_bearing = duration.groupby(["experiment", "bearing"]).duration
    assert (by_bearing.max() - by_bearing.min()).lt(1e-9).all()
    grouped = [part.duration.nunique() for _, part in duration.groupby("experiment")]
    assert all(count >= 1 for count in grouped)
    endpoints = by_bearing.first().groupby(level=0)
    assert (endpoints.max() - endpoints.min()).lt(1e-9).all()
    return dict(mean=float(y.mean()), median=float(np.median(y)),
                duration_by_fit_experiment=endpoints.first().to_dict(),
                fit_stage_thresholds=np.quantile(y, [1/3, 2/3]).tolist())


def baseline_predict(family, config, meta, beginnings):
    if family in ("Mean", "Median"):
        return np.full(len(meta), config[family.lower()])
    remaining = np.array(list(config["duration_by_fit_experiment"].values())) - age(meta, beginnings)[:, None]
    survived = remaining >= 0
    return np.divide(np.maximum(remaining, 0).sum(axis=1), survived.sum(axis=1),
                     out=np.zeros(len(meta)), where=survived.any(axis=1))


class Recurrent(nn.Module):
    def __init__(self, family, features):
        super().__init__()
        recurrent = nn.LSTM if family == "LSTM" else nn.GRU
        self.recurrent = recurrent(features, HIDDEN, num_layers=1, batch_first=True)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        sequence, _ = self.recurrent(x)
        return self.head(sequence[:, -1]).squeeze(-1)


def rmse(y, predicted):
    return float(np.sqrt(np.mean((np.maximum(predicted, 0) - y) ** 2)))


def fit_model(family, params, seed, arrays, validation=None, budget=None):
    started = perf_counter()
    x = model_input(arrays, family)
    y = arrays["y_hours"]
    history = []
    if family == "RF":
        model = RandomForestRegressor(**params, random_state=seed, n_jobs=THREADS)
        model.fit(x, y)
        best = None
    elif family == "XGB":
        options = dict(**params, random_state=seed, n_jobs=THREADS, tree_method="hist",
                       objective="reg:squarederror", n_estimators=budget or 300)
        if validation is not None:
            options["early_stopping_rounds"] = 20
            options["eval_metric"] = clipped_rmse
        model = xgb.XGBRegressor(**options)
        evaluations = [] if validation is None else [(validation["X_flat"], validation["y_hours"])]
        model.fit(x, y, eval_set=evaluations, verbose=False)
        best = budget if validation is None else model.best_iteration + 1
        if validation is not None:
            history = [dict(step=i, validation_rmse=v) for i, v in enumerate(
                model.evals_result()["validation_0"]["clipped_rmse"], start=1)]
    else:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        center = float(y.mean())
        scale = float(y.std()) or 1.0
        model = Recurrent(family, x.shape[-1]).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=params["lr"])
        train_x = torch.as_tensor(x, device=DEVICE)
        train_y = torch.as_tensor((y - center) / scale, dtype=torch.float32, device=DEVICE)
        order = torch.Generator().manual_seed(seed)
        best, best_rmse, checkpoint = None, math.inf, None
        for epoch in range(1, (budget or MAX_EPOCHS) + 1):
            model.train()
            losses = []
            for index in torch.randperm(len(x), generator=order).split(BATCH):
                index = index.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.mse_loss(model(train_x[index]), train_y[index])
                loss.backward()
                optimizer.step()
                losses.append((loss.detach(), len(index)))
            row = dict(step=epoch, train_scaled_mse=float(sum(loss * n for loss, n in losses) / len(x)))
            if validation is not None:
                prediction = predict(family, model, validation, dict(center=center, scale=scale))
                score = rmse(validation["y_hours"], prediction)
                row["validation_rmse"] = score
                if score < best_rmse:
                    best, best_rmse = epoch, score
                    checkpoint = {key: value.detach().clone() for key, value in model.state_dict().items()}
            history.append(row)
        if checkpoint is not None:
            model.load_state_dict(checkpoint)
        else:
            best = budget
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        return model, dict(center=center, scale=scale, best=best, seconds=perf_counter()-started,
                           parameters=sum(p.numel() for p in model.parameters())), history
    return model, dict(best=best, seconds=perf_counter()-started, parameters=None), history


def clipped_rmse(y, predicted):
    return rmse(y, predicted)


def predict(family, model, arrays, config):
    x = model_input(arrays, family)
    if family in ("LSTM", "GRU"):
        model.eval()
        device = next(model.parameters()).device
        with torch.inference_mode():
            output = torch.cat([model(batch.to(device)).cpu() for batch in
                                torch.from_numpy(x).split(512)]).numpy()
        output = output.astype(np.float64) * config["scale"] + config["center"]
    else:
        output = model.predict(x)
    return np.maximum(output, 0).astype(np.float64)


def tune(test, family):
    candidates = []
    for index, params in enumerate(GRIDS[family]):
        directions = []
        for run in RUNS:
            if run == test:
                continue
            cache = RESULTS / "inner" / test / family / f"candidate_{index}_{run}.json"
            cache.parent.mkdir(parents=True, exist_ok=True)
            if cache.exists():
                row = read_json(cache)
                assert row["params"] == params
            else:
                fold = DATA / f"test_{test}" / f"validate_{run}"
                fit, _ = load(fold, "fit")
                val, _ = load(fold, "validation")
                model, state, history = fit_model(family, params, SEEDS[0], fit, val)
                row = dict(candidate=index, params=params, validation=run,
                           fit=[r for r in RUNS if r not in (test, run)][0],
                           validation_rmse=rmse(val["y_hours"], predict(family, model, val, state)),
                           **state, history=history)
                write_json(cache, row)
                print(test, family, index, run, round(row["validation_rmse"], 3), flush=True)
            directions.append(row)
        budgets = [direction["best"] for direction in directions if direction["best"] is not None]
        candidates.append(dict(candidate=index, params=params, directions=directions,
                               inner_rmse=float(np.mean([r["validation_rmse"] for r in directions])),
                               final_budget=math.floor(np.mean(budgets) + .5) if budgets else None))
    return min(candidates, key=lambda candidate: candidate["inner_rmse"]), candidates


def freeze(test):
    dest = MODELS / test
    dest.mkdir(parents=True, exist_ok=True)
    manifest = CONFIG / f"{test}_freeze.json"
    if manifest.exists():
        verify_hashes(read_json(manifest))
        return
    outer = DATA / f"test_{test}" / "outer_refit"
    fit, meta = load(outer, "fit")
    prep = outer / "preprocessing.json"
    import shutil
    shutil.copyfile(prep, dest / "preprocessing.json")
    write_json(dest / "baselines.json", baseline_fit(fit["y_hours"], meta))
    configurations = {}
    for family in GRIDS:
        chosen, candidates = tune(test, family)
        configurations[family] = dict(selected=chosen["candidate"], params=chosen["params"],
                                      budget=chosen["final_budget"], inner_rmse=chosen["inner_rmse"])
        write_json(CONFIG / f"{test}_{family}_selection.json",
                   dict(selected=chosen["candidate"], candidates=candidates))
        for seed in SEEDS:
            stem = dest / f"{family}_{seed}"
            metadata = stem.with_suffix(".json")
            if metadata.exists():
                existing = read_json(metadata)
                assert existing["config"] == configurations[family]
                assert digest(ROOT / existing["model_file"]) == existing["model_sha256"]
                continue
            model, state, history = fit_model(family, chosen["params"], seed, fit,
                                              budget=chosen["final_budget"])
            if family == "RF":
                path = stem.with_suffix(".joblib")
                joblib.dump(model, path, compress=3)
            elif family == "XGB":
                path = stem.with_suffix(".ubj")
                model.save_model(path)
            else:
                path = stem.with_suffix(".pt")
                torch.save({key: value.cpu() for key, value in model.state_dict().items()}, path)
            write_json(metadata, dict(family=family, seed=seed, fold=test,
                                      feature_count=int(fit["X_seq"].shape[-1]),
                                      training_device=str(DEVICE) if family in ("LSTM", "GRU") else "cpu",
                                      model_file=path.relative_to(ROOT).as_posix(),
                                      model_sha256=digest(path), config=configurations[family],
                                      **state, history=history))
            print(test, family, "refit", seed, round(state["seconds"], 2), flush=True)
    paths = list(dest.iterdir()) + [CONFIG / "batch_b_plan.json", prep, outer / "fit.npz",
                                    outer / "fit_metadata.csv"]
    paths += list(CONFIG.glob(f"{test}_*_selection.json"))
    write_json(manifest, dict(test=test, seeds=list(SEEDS), artifacts={
        path.relative_to(ROOT).as_posix(): digest(path) for path in sorted(paths)
    }, configurations=configurations))
    verify_hashes(read_json(manifest))
    print(test, "frozen", flush=True)


def verify_hashes(manifest):
    for name, expected in manifest["artifacts"].items():
        assert digest(ROOT / name) == expected, name


def reload_model(info):
    path = ROOT / info["model_file"]
    if info["family"] == "RF":
        return joblib.load(path)
    if info["family"] == "XGB":
        model = xgb.XGBRegressor(n_jobs=THREADS)
        model.load_model(path)
        return model
    model = Recurrent(info["family"], info["feature_count"])
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model


def archive_inner_xgb():
    """Persist each XGBoost candidate checkpoint and validate its selection score."""
    for test in RUNS:
        dest = MODELS / "inner_xgb" / test
        dest.mkdir(parents=True, exist_ok=True)
        selection = read_json(CONFIG / f"{test}_XGB_selection.json")
        for candidate in selection["candidates"]:
            for direction in candidate["directions"]:
                run = direction["validation"]
                name = f"candidate_{candidate['candidate']}_validate_{run}"
                score_path = dest / f"{name}.json"
                if score_path.exists():
                    metadata = read_json(score_path)
                    assert digest(dest / f"{name}.ubj") == metadata["model_sha256"]
                    assert digest(dest / f"{name}_predictions.csv") == metadata["predictions_sha256"]
                    continue
                fold = DATA / f"test_{test}" / f"validate_{run}"
                fit, _ = load(fold, "fit")
                validation, meta = load(fold, "validation")
                model, state, _ = fit_model("XGB", candidate["params"], SEEDS[0], fit, validation)
                expected = direction["validation_rmse"]
                predicted = predict("XGB", model, validation, state)
                np.testing.assert_allclose(rmse(validation["y_hours"], predicted), expected,
                                           rtol=1e-8, atol=1e-6)
                assert state["best"] == direction["best"]
                checkpoint = dest / f"{name}.ubj"
                prediction_file = dest / f"{name}_predictions.csv"
                model.save_model(checkpoint)
                meta.assign(prediction_hours=predicted).to_csv(prediction_file, index=False)
                loaded = xgb.XGBRegressor(n_jobs=THREADS)
                loaded.load_model(checkpoint)
                np.testing.assert_array_equal(predict("XGB", loaded, validation, state), predicted)
                write_json(score_path, dict(params=candidate["params"], seed=SEEDS[0],
                                            validation=run, inner_fit=direction["fit"],
                                            best_round=state["best"], validation_rmse=expected,
                                            model_sha256=digest(checkpoint),
                                            predictions_sha256=digest(prediction_file)))


def run():
    for path in (MODELS, RESULTS, CONFIG):
        path.mkdir(exist_ok=True)
    plan = CONFIG / "batch_b_plan.json"
    if plan.exists():
        assert read_json(plan) == PLAN
    else:
        write_json(plan, PLAN)
    import prepare_ims
    verify_report = ROOT / "processed_IMS" / "verification.json"
    # Execute the Batch A verifier without rewriting its frozen report.
    original_writer = prepare_ims.save_json
    try:
        prepare_ims.save_json = lambda path, report: None
        prepare_ims.verify()
    finally:
        prepare_ims.save_json = original_writer
    hardware = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                    processor=platform.processor(), logical_cpus=os.cpu_count(), torch=torch.__version__,
                    cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if DEVICE.type == "cuda" else None,
                    recurrent_device=str(DEVICE), sklearn=sklearn.__version__,
                    xgboost=xgb.__version__, numpy=np.__version__, pandas=pd.__version__,
                    batch_a_verification_sha256=digest(verify_report))
    if not (CONFIG / "batch_b_environment.json").exists():
        write_json(CONFIG / "batch_b_environment.json", hardware)
    print(hardware, flush=True)
    for test in RUNS:
        freeze(test)
    archive_inner_xgb()


if __name__ == "__main__":
    run()
