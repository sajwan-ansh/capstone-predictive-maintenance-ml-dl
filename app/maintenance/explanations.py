"""Local explanations for a single prepared prediction window."""
import numpy as np
import pandas as pd
import xgboost as xgb

from .scenarios import intervene


def tree_shap(predictor, dataset, history, fold, seed):
    with predictor.lock:
        model, _ = predictor.load(dataset, "XGBoost", fold, seed, "cpu")
        matrix = xgb.DMatrix(history.tensor().reshape(1, -1), feature_names=model.feature_names, nthread=2)
        values = model.predict(matrix, pred_contribs=True)[0]
        margin = float(model.predict(matrix, output_margin=True)[0])
    grouped = values[:-1].reshape(history.steps, -1).sum(axis=0, dtype=np.float64)
    base = float(values[-1])
    np.testing.assert_allclose(grouped.sum() + base, margin, rtol=2e-5, atol=2e-4)
    return pd.DataFrame({"Input": history.features, "Contribution": grouped}), base, margin


def sensitivity(predictor, dataset, family, history, fold, seed):
    batch = np.stack([history.tensor(), *(intervene(history, omitted=(feature,)).tensor()
                                          for feature in history.features)])
    output, _ = predictor.predict(dataset, batch, (family,), fold, seed)
    predictions = output[family]
    return pd.DataFrame({"Input": history.features, "Change in RUL": predictions[1:] - predictions[0]})
