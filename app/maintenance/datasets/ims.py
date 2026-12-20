"""IMS bearing replay and fold-specific feature preprocessing."""
from functools import cached_property

import numpy as np
import pandas as pd

from . import History, csv_input, identifier, numeric

TIME = "timestamp"
ASSET = "bearing"


class Bearing:
    def __init__(self, registry, fold):
        self.registry = registry
        self.fold = fold
        config = registry.ims_preprocessing(fold)
        self.features = tuple(config["feature_names"])
        self.means = np.asarray(config["means"])
        self.scales = np.asarray(config["scales"])
        self.columns = [ASSET, TIME, *self.features]

    @cached_property
    def examples(self):
        frame = pd.read_csv(self.registry.path("processed_IMS/rul_targets.csv"),
                            parse_dates=[TIME], float_precision="round_trip")
        return frame.loc[frame.experiment.eq(self.fold), self.columns].copy()

    def upload(self, content):
        rows = csv_input(content, self.columns)
        identifier(rows, ASSET)
        numeric(rows, list(self.features))
        try:
            rows[TIME] = pd.to_datetime(rows[TIME], format="ISO8601", errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError("Use ISO timestamps such as 2004-02-12T10:32:39 with consistent local clock time.") from error
        if (rows[TIME].isna().any() or not pd.api.types.is_datetime64_any_dtype(rows[TIME])
                or rows[TIME].dt.tz is not None or rows.duplicated([ASSET, TIME]).any()):
            raise ValueError("Timestamps must be unambiguous, timezone-free, and unique within each bearing.")
        return rows.sort_values([ASSET, TIME])

    def history(self, rows, anchor):
        observed = rows.loc[rows[TIME].le(anchor)].sort_values(TIME).tail(7)
        if (len(observed) != 7 or observed[TIME].iloc[-1] != anchor
                or observed[ASSET].nunique() != 1
                or not observed[TIME].diff().dropna().between(pd.Timedelta(0), pd.Timedelta(minutes=15),
                                                              inclusive="right").all()):
            raise ValueError("Clean IMS inference needs seven consecutive observations ending at the selected "
                             "timestamp with positive gaps of at most 15 minutes.")
        values = (observed[list(self.features)].to_numpy() - self.means) / self.scales
        return History(values.astype(np.float32), self.features, 7)
