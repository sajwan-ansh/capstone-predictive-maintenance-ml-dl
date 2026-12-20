"""FD004 replay and operating-regime preprocessing."""
from functools import cached_property

import joblib
import numpy as np
import pandas as pd

from . import History, csv_input, identifier, numeric
from ..settings import FD_DATA

SETTINGS = ["setting_1", "setting_2", "setting_3"]
TIME = "cycle"
ASSET = "engine_id"


class FD004:
    def __init__(self, registry):
        self.registry = registry
        self.features = tuple(registry.read(f"{FD_DATA}/configuration/selected_sensors.json"))
        self.columns = [ASSET, TIME, *SETTINGS, *self.features]

    @cached_property
    def examples(self):
        path = self.registry.path(self.registry.fd_replay)
        if path.name.endswith(".csv.gz"):
            return pd.read_csv(path, float_precision="round_trip")[self.columns]
        columns = [ASSET, TIME, *SETTINGS, *(f"sensor_{i}" for i in range(1, 22))]
        return pd.read_csv(path,
                           sep=r"\s+", header=None, names=columns, float_precision="round_trip")[self.columns]

    @cached_property
    def preprocessing(self):
        directory = f"{FD_DATA}/preprocessing"
        scaler = joblib.load(self.registry.path(f"{directory}/setting_scaler.joblib"))
        kmeans = joblib.load(self.registry.path(f"{directory}/kmeans.joblib"))
        stats = [pd.read_csv(self.registry.path(f"{directory}/{name}.csv"), index_col=0,
                             float_precision="round_trip") for name in ("regime_means", "safe_regime_stds")]
        return scaler, kmeans, *stats

    def upload(self, content):
        rows = csv_input(content, self.columns)
        identifier(rows, ASSET)
        numeric(rows, [TIME, *SETTINGS, *self.features])
        cycles = rows[TIME]
        if (cycles.lt(1) | cycles.mod(1).ne(0)).any() or rows.duplicated([ASSET, TIME]).any():
            raise ValueError("Cycle numbers must be positive integers and unique within each engine.")
        rows = rows.sort_values([ASSET, TIME])
        if rows.groupby(ASSET)[TIME].diff().dropna().ne(1).any():
            raise ValueError("Engine histories must contain consecutive cycles.")
        return rows

    def history(self, rows, anchor):
        observed = rows.loc[rows[TIME].le(anchor)].sort_values(TIME).tail(30)
        if observed.empty or observed[TIME].iloc[-1] != anchor or observed[ASSET].nunique() != 1:
            raise ValueError("Select an existing cycle from a single engine.")
        scaler, kmeans, means, scales = self.preprocessing
        regimes = kmeans.predict(scaler.transform(observed[SETTINGS]))
        values = (observed[list(self.features)].to_numpy() - means.loc[regimes, list(self.features)].to_numpy())
        values /= scales.loc[regimes, list(self.features)].to_numpy()
        return History(values.astype(np.float32), self.features, 30)
