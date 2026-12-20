"""Load frozen predictors and share one canonical input across families."""
from functools import lru_cache
from time import perf_counter
from threading import RLock

import joblib
import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from torch import nn

from .settings import FD, MODELS, UNITS


class Recurrent(nn.Module):
    def __init__(self, family, inputs, width, layers=1, fd_config=None):
        super().__init__()
        kind = nn.LSTM if family == "LSTM" else nn.GRU
        self.recurrent = kind(inputs, width, num_layers=layers, batch_first=True)
        if fd_config is None:
            self.head = nn.Linear(width, 1)
        else:
            self.regression = nn.Linear(width, 1)
            self.register_buffer("target_mean", torch.tensor(fd_config["target_mean"], dtype=torch.float32))
            self.register_buffer("target_std", torch.tensor(fd_config["target_std"], dtype=torch.float32))

    def forward(self, values):
        seq, _ = self.recurrent(values)
        end = seq[:, -1]
        if hasattr(self, "head"):
            return self.head(end).squeeze(-1)
        return self.regression(end).squeeze(-1) * self.target_std + self.target_mean


class Predictor:
    def __init__(self, registry):
        self.registry = registry
        self.lock = RLock()
        torch.set_num_threads(2)

    @lru_cache(maxsize=48)
    def load(self, dataset, family, fold, seed, device):
        path, record = self.registry.model(dataset, family, fold, seed)
        if family == "Random Forest":
            model = joblib.load(path)
            model.n_jobs = 2
        elif family == "XGBoost":
            model = xgb.Booster(params={"device": "cpu", "nthread": 2}, model_file=path)
        else:
            state = torch.load(path, weights_only=True, map_location="cpu")
            if dataset == FD:
                config = state["config"]
                model = Recurrent(family, config["input_size"], config["hidden_size"],
                                  config["recurrent_layers"], config)
                state = state["state_dict"]
            else:
                model = Recurrent(family, record["feature_count"], 64)
            model.load_state_dict(state)
            model.to(device).eval()
        return model, record

    @staticmethod
    def device(dataset, family, override=None):
        if family in MODELS[:2]:
            return "cpu"
        return override or ("cuda" if dataset == FD and torch.cuda.is_available() else "cpu")

    def predict(self, dataset, tensor, families=MODELS, fold=None, seed=42, device=None):
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        if tensor.ndim == 2:
            tensor = tensor[None]
        shape = (30, 17) if dataset == FD else (7, len(self.registry.ims_preprocessing(fold)["feature_names"]))
        if tensor.ndim != 3 or tensor.shape[1:] != shape or not len(tensor) or not np.isfinite(tensor).all():
            raise ValueError(f"Expected finite model inputs with trailing dimensions {shape}.")
        flat = tensor.reshape(len(tensor), -1)
        output, timing = {}, {}
        with self.lock:
            for family in families:
                active = self.device(dataset, family, device)
                model, record = self.load(dataset, family, fold, seed, active)
                start = perf_counter()
                if family == "Random Forest":
                    values = model.predict(flat)
                elif family == "XGBoost":
                    values = model.inplace_predict(flat)
                else:
                    with torch.inference_mode():
                        batches = torch.from_numpy(tensor).split(512)
                        values = torch.cat([model(batch.to(active)).cpu() for batch in batches]).numpy()
                    if dataset != FD:
                        values = values.astype(np.float64) * record["scale"] + record["center"]
                output[family] = np.maximum(np.asarray(values, dtype=np.float64), 0)
                timing[family] = {"Device": active.upper(), "Inference ms": (perf_counter() - start) * 1000}
        return output, timing

    def compare(self, dataset, history, fold=None, seed=42, reference=None):
        output, timing = self.predict(dataset, history.tensor(), fold=fold, seed=seed)
        rows = []
        for name, values in output.items():
            row = {"Model": name, "Predicted RUL": values[0], "Unit": UNITS[dataset], **timing[name]}
            if reference is not None:
                error = values[0] - reference
                row.update({"Reference RUL": reference, "Signed error": error, "Absolute error": abs(error)})
            rows.append(row)
        return pd.DataFrame(rows)
