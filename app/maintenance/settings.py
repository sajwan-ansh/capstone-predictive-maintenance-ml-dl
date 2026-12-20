"""Application settings and research artifact paths."""
import os
from pathlib import Path

FD = "FD004"
IMS = "IMS Bearing"
DATASETS = (FD, IMS)
MODELS = ("Random Forest", "XGBoost", "LSTM", "GRU")
CODES = dict(zip(MODELS, ("RF", "XGB", "LSTM", "GRU")))
FOLDS = ("set1", "set2", "set3")
SEEDS = (42, 43, 44)
UNITS = {FD: "operating cycles", IMS: "calendar hours"}
FD_DATA = "processed_FD004"
FD_RESULTS = "experiments_FD004/batch3/results"
IMS_RESULTS = "experiments_IMS/results/outer"
IMS_BATCH = "experiments_IMS/batch_c/results"


def research_root() -> Path:
    value = os.environ.get("PMA_RESEARCH_ROOT")
    if not value:
        # Community Cloud checks out the application inside the research repository.
        return Path(__file__).resolve().parents[2]
    return Path(value).expanduser().resolve()
