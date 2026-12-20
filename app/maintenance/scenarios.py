"""Reproducible single-history interventions in normalized feature space."""
import numpy as np

from .datasets import History


def intervene(history, *, noise=0.0, noise_features=None, omitted=(), retain=None, seed=42):
    keep = len(history.values) if retain is None else retain
    if not 1 <= keep <= len(history.values) or not np.isfinite(noise) or noise < 0:
        raise ValueError("Invalid retained history or Gaussian noise level.")
    values = history.values.copy()
    if noise:
        rng = np.random.default_rng(seed)
        draws = rng.standard_normal(values.shape).astype(np.float32)
        selected = list(range(len(history.features))) if noise_features is None else [
            history.features.index(feature) for feature in noise_features
        ]
        values[:, selected] += np.float32(noise) * draws[:, selected]
    if omitted:
        values[:, [history.features.index(feature) for feature in omitted]] = 0
    return History(values[-keep:], history.features, history.steps)
