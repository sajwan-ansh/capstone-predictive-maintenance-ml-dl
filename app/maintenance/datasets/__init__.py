"""Dataset adapters and shared input validation."""
from dataclasses import dataclass
from io import BytesIO

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class History:
    values: np.ndarray
    features: tuple[str, ...]
    steps: int

    def __post_init__(self):
        if (self.values.ndim != 2 or self.values.shape[1] != len(self.features)
                or not 1 <= len(self.values) <= self.steps or not np.isfinite(self.values).all()):
            raise ValueError("History has an invalid shape, insufficient observations, or nonfinite values.")

    def tensor(self):
        return np.pad(self.values, ((self.steps - len(self.values), 0), (0, 0)), mode="edge").astype(np.float32)


def csv_input(content, columns):
    if len(content) > 20_000_000:
        raise ValueError("CSV must be at most 20 MB.")
    frame = pd.read_csv(BytesIO(content))
    missing = sorted(set(columns) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(columns))
    if missing or extra:
        raise ValueError(f"CSV schema mismatch. Missing: {', '.join(missing) or 'none'}. "
                         f"Unexpected: {', '.join(extra) or 'none'}. Use the template for the selected dataset and fold.")
    if frame.empty:
        raise ValueError("The CSV contains no observations.")
    return frame.loc[:, columns].copy()


def numeric(frame, columns):
    for name in columns:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    if not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
        raise ValueError("All sensor or feature measurements must be finite numbers.")


def identifier(frame, name):
    if frame[name].isna().any() or frame[name].astype(str).str.strip().eq("").any():
        raise ValueError(f"{name} must be present on every observation.")
