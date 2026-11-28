# Robust and Explainable Predictive Maintenance

BTech capstone: comparative evaluation of Random Forest, XGBoost, LSTM and GRU for remaining useful life prediction. FD004 preprocessing is complete in the original notebook; model training and IMS Bearing experiments are pending.

## Setup
Use Python 3.13.5 (original preprocessing environment). Install `pip install -r requirements.txt`. Obtain NASA C-MAPSS FD004 and place `train_FD004.txt`, `test_FD004.txt`, and `RUL_FD004.txt` in `data/raw/CMAPSSData/`, or set `CMAPSS_DATA_PATH`. Open the repository in Jupyter or VS Code.

Run notebooks 01, 02 and 03. Notebooks 02 and 03 execute their predecessor to reconstruct state, so running 03 alone also executes the earlier stages. Outputs are written to `data/processed/FD004/`. Raw data and generated arrays are excluded from Git.

## Recorded results
199 fitting, 50 validation, 248 official test engines; six regimes, 17 sensors, 30-cycle windows, 510 flattened features, 102,463 windows. All 248 final RUL labels matched. Twenty generated artifacts were verified in the original run.

## Verification and limitations
Saved outputs and findings originate from the original notebook. The reorganized notebooks were syntax and format checked, not rerun because raw FD004 files were unavailable. EDA preceded the split; preprocessing parameters were fitted on fitting engines only. Window size, padding and sensor 16 scale floor are initial choices, not optimized. No predictive performance is claimed. The configuration snapshot records the original environment; plotting dependencies are not pinned because exact versions were not recorded.