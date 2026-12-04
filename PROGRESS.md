# FD004 capstone progress

**Research title**

A Comparative Evaluation of Machine Learning and Deep Learning Frameworks for Robust and Explainable Predictive Maintenance

## Batch 1

Steps 18–20 are complete. The preprocessing and Batch 1 artifacts were verified against 47 recorded file hashes. All original notebook cells through Step 20 match the Batch 2 backup.

## Batch 2

Steps 21–22 are complete. The backup is `04_FD004_Model_Development.before_batch2.ipynb.bak`. PyTorch 2.8.0+cu126 was installed in the project-local `.venv_fd004_dl` environment using Python 3.13.5, with core analysis packages inherited from Anaconda base. The CUDA matrix-multiplication probe succeeded on the RTX 4050 Laptop GPU with driver 576.02.

| Architecture | Trainable parameters | Epochs run | Best epoch | Validation RMSE | Maximum CPU/GPU prediction difference |
|---|---:|---:|---:|---:|---:|
| LSTM | 21,313 | 8 | 1 | 57.7143 | 0.04953 cycles |
| GRU | 16,001 | 10 | 3 | 55.3523 | 0.00079 cycles |

Both runs used a single recurrent layer with hidden size 64, a shared linear head design, Adam at 0.001, batch size 256, seed 42, and early stopping after seven epochs without improvement in clipped validation RMSE. The head used fitting-only target statistics to express its output in RUL cycles before computing MSE. The LSTM checkpoint was retained after the initial cross-device tolerance check failed. Reloading reproduced its selected GPU RMSE, and both models reproduced their saved CPU predictions in a fresh process. Cross-device predictions were within 0.1 cycles.

GRU had the lowest window-level RMSE and NASA score on this validation split. XGBoost had the lowest MAE. Among the 11,955 validation windows, the 120 highest-penalty samples accounted for 95.48% of the Random Forest NASA score and 97.88% of the XGBoost score. These are descriptive validation results from a single engine split and seed. Validation also served checkpoint selection. The official FD004 test benchmark remains reserved for final evaluation.

## Batch 2 outputs

- `experiments_FD004/results/` contains the seven-method comparison and predictions, recurrent histories, per-model metrics and predictions, and Random Forest–XGBoost residual diagnostics.
- `experiments_FD004/models/` contains `lstm_best.pt` and `gru_best.pt`.
- `experiments_FD004/configuration/` contains `batch2_environment.json`, `lstm_settings.json`, and `gru_settings.json`.
- `experiments_FD004/figures/` contains both learning curves, both actual-versus-predicted plots, and the seven-method comparison plot.

## Batch 3

Steps 23–29 are complete in `04_FD004_Model_Development.ipynb`. The pre-edit backup is `04_FD004_Model_Development.before_batch3.ipynb.bak`. All 48 existing notebook cells were preserved.

The validation-only sensitivity experiment selected the LSTM at learning rate 0.0003, epoch 2, and retained the original GRU at 0.001, epoch 3. The baseline parameters and four final model files were frozen with SHA-256 hashes before the 248 official terminal windows were loaded. XGBoost led the clean official benchmark with RMSE 35.67 and MAE 26.05 cycles. LSTM led mean RMSE under five-channel zero imputation and the controlled five-cycle history cap. Sensor 11 led the validation perturbation ranking for Random Forest, XGBoost, and LSTM. Sensor 4 led for GRU.

The [Batch 3 research report](experiments_FD004/batch3/RESEARCH_REPORT.md) links the benchmark predictions, bootstrap intervals, robustness results, sensor attribution, extreme engine errors, and publication figures. The official prediction metrics were independently recalculated and checked against the saved tables. All nine figure pairs and the final model hashes were verified.

## IMS Bearing and cross-dataset research

IMS-1 through IMS-34 are complete. GRU had the lowest IMS experiment-balanced RMSE (215.14 hours), and Age had the lowest pooled RMSE (236.57 hours). All four trained models had negative R? on every complete held-out IMS experiment. XGBoost led the FD004 official benchmark at 35.67 cycles RMSE. The standalone application is planned for Batch D. [IMS progress](PROGRESS_IMS.md) ? [Cross-dataset comparison](CROSS_DATASET_COMPARISON.md)
