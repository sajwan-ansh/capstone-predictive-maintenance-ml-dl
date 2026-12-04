# Methodology

The project predicts uncapped remaining useful life in operational cycles from NASA C-MAPSS FD004. Engine-based partitioning produces 199 fitting and 50 validation engines. The 248 official test engines are held out during training and configuration selection.

Standardized operating settings are clustered into six regimes. Sensor selection and normalization retain 17 channels, with regime-specific fitting statistics applied to all partitions. A 30-cycle window advances by one cycle, and short histories repeat the initial observation as left padding. Random Forest and XGBoost receive the resulting 510 flattened values. LSTM and GRU receive the same information as a 30 × 17 sequence. Mean, median, and cycle-conditioned mean RUL baselines use fitting data only.

The recurrent candidates were selected by clipped validation RMSE and model hashes were frozen before benchmark access. The official benchmark pairs one terminal prediction with each test engine and bootstraps the same engines across all methods. Robustness applies seeded noise before padding, replaces entire channels with normalized zero for mean imputation, and caps available history before repadding. Validation sensor importance uses within-engine circular trajectory shifts before window reconstruction. XGBoost TreeSHAP uses a separate seeded validation sample.

[Preprocessing notebook](../01_CMAPSS_EDA.ipynb) · [Model notebook](../04_FD004_Model_Development.ipynb) · [Frozen model manifest](../experiments_FD004/batch3/configuration/frozen_models.json)
