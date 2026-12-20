"""Resolve and verify the frozen research artifacts."""
import hashlib
import json
from functools import lru_cache

from .evidence import TABLES
from .settings import FD, FD_DATA, FOLDS, IMS, MODELS, CODES, SEEDS, IMS_RESULTS

FD_FREEZE = "experiments_FD004/batch3/configuration/frozen_models.json"
FD_SENSITIVITY = "experiments_FD004/batch3/sensitivity/models/lstm_best.pt"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Registry:
    def __init__(self, root):
        self.root = root.resolve()
        fd = self.read(FD_FREEZE)["models"]
        if fd["LSTM"]["path"] != FD_SENSITIVITY:
            raise ValueError("FD004 freeze manifest does not select the approved sensitivity LSTM.")
        self.fd = fd
        self.ims = {fold: self.read(f"experiments_IMS/configuration/{fold}_freeze.json") for fold in FOLDS}
        frozen = {info["path"]: info["sha256"] for info in fd.values()}
        for manifest in self.ims.values():
            frozen.update(manifest["artifacts"])
        self.frozen = frozen
        self.fd_replay = ("CMAPSSData/test_FD004.txt" if (self.root / "CMAPSSData/test_FD004.txt").is_file()
                          else "app/assets/fd004_replay.csv.gz")
        self.fd_fixture = ("processed_FD004/arrays/X_test_final.npy"
                           if (self.root / "processed_FD004/arrays/X_test_final.npy").is_file()
                           else "app/assets/X_test_final.npy")
        fixtures = [
            self.fd_replay, self.fd_fixture, "processed_IMS/rul_targets.csv",
            *(f"{FD_DATA}/{name}" for name in (
                "configuration/selected_sensors.json", "configuration/ml_feature_names.json",
                "configuration/preprocessing_config.json", "metadata/metadata_test_final.csv",
                "preprocessing/setting_scaler.joblib", "preprocessing/kmeans.joblib",
                "preprocessing/regime_means.csv", "preprocessing/safe_regime_stds.csv",
            )),
        ]
        for fold in FOLDS:
            fixtures.extend((f"processed_IMS/model_ready/test_{fold}/outer_refit/test.npz",
                             f"processed_IMS/model_ready/test_{fold}/outer_refit/test_metadata.csv",
                             f"{IMS_RESULTS}/{fold}_predictions.csv"))
        self.required = sorted(set(TABLES).union(fixtures, frozen, [FD_FREEZE]))
        self.verify()
        for fold in FOLDS:
            for seed in SEEDS:
                for family in MODELS:
                    self.model(IMS, family, fold, seed)

    def path(self, relative):
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError(f"Artifact escapes research root: {relative}")
        if not path.is_file():
            raise FileNotFoundError(f"Missing research artifact: {path}")
        return path

    def read(self, relative):
        return json.loads(self.path(relative).read_text(encoding="utf-8"))

    def verify(self):
        for relative in self.required:
            self.path(relative)
        for relative, expected in self.frozen.items():
            if digest(self.path(relative)) != expected:
                raise ValueError(f"Frozen artifact hash mismatch: {relative}")

    @lru_cache(maxsize=40)
    def model(self, dataset, family, fold=None, seed=42):
        if dataset == FD:
            record = self.fd[family]
            return self.path(record["path"]), record
        if fold not in FOLDS or seed not in SEEDS:
            raise ValueError("Select a registered IMS outer fold and training seed.")
        code = CODES[family]
        relative = f"experiments_IMS/models/{fold}/{code}_{seed}.json"
        manifest = self.ims[fold]["artifacts"]
        record = self.read(relative)
        if (relative not in manifest or manifest.get(record["model_file"]) != record["model_sha256"]
                or (record["family"], record["seed"], record["fold"]) != (code, seed, fold)
                or record["feature_count"] != len(self.ims_preprocessing(fold)["feature_names"])):
            raise ValueError(f"Incompatible frozen model metadata: {relative}")
        return self.path(record["model_file"]), record

    @lru_cache(maxsize=3)
    def ims_preprocessing(self, fold):
        relative = f"experiments_IMS/models/{fold}/preprocessing.json"
        other = f"processed_IMS/model_ready/test_{fold}/outer_refit/preprocessing.json"
        if digest(self.path(other)) != self.ims[fold]["artifacts"][relative]:
            raise ValueError(f"Model-ready and checkpoint preprocessing differ for {fold}.")
        return self.read(relative)
