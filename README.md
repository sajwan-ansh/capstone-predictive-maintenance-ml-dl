# A Comparative Evaluation of Machine Learning and Deep Learning Frameworks for Robust and Explainable Predictive Maintenance

[![Launch App](https://img.shields.io/badge/Launch%20App-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://predictive-maintenance-analytics-ansh.streamlit.app/)

## Project overview

This research capstone compares four trained remaining useful life (RUL) predictors and three baselines on NASA C-MAPSS FD004 and IMS Bearing. FD004 Steps 1?29 and IMS Steps 1?34 are complete. The repository contains executed notebooks, fitted artifacts, recorded predictions, model checkpoints, analysis scripts, and publication figures.

## Research problem and objectives

Accurate RUL prediction from turbofan sensor histories supports maintenance planning. Large overestimates can have different consequences from underestimates, and performance under incomplete or perturbed measurements can differ from clean benchmark performance. The project compares clean prediction error, asymmetric NASA scoring, sensor and history robustness, sensor attribution, and computational efficiency.

## Dataset and methodology

FD004 contains 249 training engines and 248 official test engines, with six operating conditions and two degradation modes. A seeded engine split allocates 199 engines to fitting and 50 to validation. The official evaluation uses one terminal window per test engine. Model selection uses validation RMSE. The selected model hashes were frozen before the official terminal data was accessed. [Data acquisition](data/README.md) · [Methodology](docs/methodology.md)

## Preprocessing pipeline

The preprocessing notebook standardizes operating settings, learns six regimes, normalizes each retained sensor by fitting-partition regime statistics, and generates 30-cycle windows. Windows with shorter history repeat the first observation as left padding. The 17 retained sensors produce 510 flattened features for tree regressors and 30 × 17 tensors for recurrent models. Targets are uncapped. [Preprocessing artifacts](processed_FD004/README.md)

## Implemented models

- Fitting-only mean RUL, median RUL, and mean RUL conditioned on observed cycle.
- Random Forest and XGBoost regressors on flattened windows.
- LSTM and GRU regressors on temporal sequences with comparable recurrent widths and linear output heads. A limited learning-rate experiment selected LSTM at 0.0003 and retained GRU at 0.001.

## Experimental evaluation metrics

The project reports RMSE, MAE, R², NASA prognostic score, mean NASA score, prediction bias, overestimation frequency, and maximum positive error. Validation adds engine-balanced metrics. The official terminal RMSE and MAE include paired engine-bootstrap uncertainty based on 5,000 draws. [Experimental results index](docs/experimental_results.md)

## Official benchmark results

| Method | RMSE (cycles) | MAE (cycles) | NASA score |
|---|---:|---:|---:|
| XGBoost | **35.67** | **26.05** | **391,680** |
| Random Forest | 39.26 | 28.88 | 392,029 |
| GRU | 39.72 | 28.79 | 1,966,670 |
| LSTM | 41.21 | 29.88 | 1,293,863 |
| Age baseline | 57.45 | 48.64 | 1,096,439 |
| Median baseline | 65.58 | 54.93 | 3,300,607 |
| Mean baseline | 72.22 | 60.36 | 9,822,054 |

![Official benchmark errors and bootstrap intervals](experiments_FD004/batch3/figures/official_model_comparison.png)

## Robustness analysis

Five seeded replicates used shared Gaussian noise and shared missing-channel masks. Under five-channel regime-mean imputation, LSTM had the lowest mean RMSE at **41.27 cycles**, up **0.16%** from its clean result. XGBoost retained the lowest mean RMSE at 0.30 normalized noise SD, while its asymmetric score increased sharply. The report also covers controlled history caps, the 11 naturally short engines, and predefined RUL bands.

![Missing sensor robustness](experiments_FD004/batch3/figures/missing_sensor_robustness.png)

## Explainability analysis

Seeded validation trajectory shifts ranked sensor 11 first by RMSE impact for Random Forest, XGBoost, and LSTM. GRU ranked sensor 4 first. XGBoost’s separate TreeSHAP analysis also ranked sensor 11 first. Missing-channel vulnerability favored different sensors for the recurrent models. These measurements describe predictive sensitivity under the tested interventions.

![Sensor perturbation importance](experiments_FD004/batch3/figures/sensor_importance_comparison.png)

## Computational efficiency

| Model | Training time (s) | CPU inference (ms/sample) | Saved size (MiB) |
|---|---:|---:|---:|
| Random Forest | 63.03 | 0.00569 | 3.037 |
| XGBoost | 6.68 | **0.00494** | 1.787 |
| Selected LSTM | 4.18 | 0.01407 | 0.086 |
| GRU | 4.17 | 0.02354 | 0.065 |

CPU inference is based on the median of three full validation runs. The tree fit used CPU for Random Forest and GPU for XGBoost. Recurrent training used CUDA. Timing and model size reflect the recorded hardware, workloads, and serialization formats.

## Key research findings

GRU achieved the lowest validation RMSE of **55.35 cycles**. XGBoost led official RMSE and MAE and had the fastest measured CPU inference among trained models. LSTM was more resilient under the tested five-channel condition. One window accounted for 62.5% of XGBoost’s official NASA score, demonstrating how strongly large overestimates can influence this metric. Sensor rankings differed across models and between trajectory shifts and zero-imputation. [Academic research report](experiments_FD004/batch3/RESEARCH_REPORT.md)

## Repository structure

```text
01_CMAPSS_EDA.ipynb                  Preprocessing and executed EDA
04_FD004_Model_Development.ipynb      Steps 17–29 and recorded outputs
batch3_fd004.py                       Benchmark and analysis driver
requirements.txt                      Analysis dependencies
requirements-dl.txt                   CUDA recurrent dependencies
data/                                 NASA acquisition instructions
processed_FD004/                      Fitted transforms and metadata
experiments_FD004/                    Batch 1/2 models, results and plots
  batch3/                             Manifest, alternatives, figures and report
docs/                                 Methodology, results index and findings
PROGRESS.md                           Completed and pending work
```

## Installation

The recorded environment used **Python 3.13.5**, Windows 11, an Intel Core i5-13420H, about 16 GiB RAM, and an RTX 4050 Laptop GPU with about 6 GiB VRAM. Recurrent experiments used **PyTorch 2.8.0+cu126**, CUDA runtime **12.6**, and NVIDIA driver **576.02**. A CUDA-capable NVIDIA GPU and compatible driver are required for the recurrent and full Batch 3 workflow. CPU is sufficient to read the archived results, preprocess the data, and fit Random Forest. XGBoost probes CUDA and can use CPU in its training cell.

From a private clone on Windows PowerShell with Python 3.13.5 active:

```powershell
python -m pip install -r requirements.txt
python -m venv --system-site-packages .venv_fd004_dl
.\.venv_fd004_dl\Scripts\python.exe -m pip install -r requirements-dl.txt
python -m jupyter lab
```

Use the main Python environment for preprocessing and tree models. Select `.venv_fd004_dl` as the recurrent notebook kernel. Batch 3 uses the project-local recurrent interpreter by default. Set `FD004_RECURRENT_PYTHON` to another compatible interpreter path if needed. Saved notebook and environment path displays were sanitized for publication.

## Dataset download

Obtain the original FD004 text files and place them under `CMAPSSData/` at the repository root, or set `CMAPSS_DATA_PATH` to the directory containing the extracted files. Generated NumPy arrays are also locally reproducible. [Dataset download instructions](data/README.md)

## Reproduce the experiments

Launch notebooks from the repository root. Use a separate scratch checkout to preserve the tracked result snapshots during reproduction.

1. Run `01_CMAPSS_EDA.ipynb` through Step 16 in the main environment to regenerate the eight arrays.
2. For a replay of the published benchmark with the frozen checkpoints, keep the shipped model files and manifest, then run `python -B batch3_fd004.py` from the main environment. The script validates frozen hashes before opening official inputs and writes reports to `experiments_FD004/batch3/`.
3. For an independent training run, use a fresh scratch checkout and move its archived `experiments_FD004` directory aside. Execute Steps 17–20 in the main kernel. Switch to the recurrent kernel, execute the Step 17 import and scoring-function definition cells, then Steps 21–22. Execute `.\.venv_fd004_dl\Scripts\python.exe -B batch3_fd004.py sensitivity`, followed by `python -B batch3_fd004.py` from the main environment. This creates a new frozen manifest and new benchmark outputs. Cell output timing and floating-point values can vary across platforms.
4. Steps 23–29 in the model notebook display the saved analysis outputs. The final CSVs and PNG/PDF figures are under `experiments_FD004/batch3/results/` and `experiments_FD004/batch3/figures/`.

## Implementation status

FD004 preprocessing, baselines, Random Forest, XGBoost, LSTM, GRU, bounded sensitivity analysis, the official benchmark, robustness, explainability, computational efficiency, and research analysis are complete. [Progress record](PROGRESS.md)

## Limitations and future work

The study uses one simulated subset, one split and a limited learning-rate comparison. Robustness experiments represent simulated perturbations. Bootstrap intervals characterize engine-sampling uncertainty for fixed models. The results support predictive associations within the tested conditions.

The standalone predictive maintenance application is planned for Batch D. The two benchmarks have different cohorts, feature representations, target units and experimental protocols. Model rankings depend on the dataset, metric and intervention.


## IMS Bearing benchmark and robustness

IMS uses three outer leave-one-experiment-out folds across four documented bearing trajectories. The input is a seven-snapshot history of vibration features with fold-local selection and scaling. The target is calendar hours until the documented acquisition endpoint. Its relationship to exact physical failure time is unknown, and the Set 3 archive extension is outside the primary labels. Overlapping windows and bearings on the same shaft limit statistical inference.

GRU achieved the best experiment-balanced RMSE at **215.14 hours**. The age baseline led pooled RMSE at **236.57 hours**. All four trained models had negative R? on every complete held-out IMS experiment. XGBoost led the FD004 official benchmark at **35.67 cycles**. LSTM had small RMSE changes under the selected five-input missing-information conditions in both datasets, with different input types and imputation protocols. [IMS research report](RESEARCH_REPORT_IMS.md) ? [Cross-dataset comparison](CROSS_DATASET_COMPARISON.md) ? [IMS progress](PROGRESS_IMS.md)

- [Preprocessing notebook](05_IMS_Preprocessing.ipynb) and [methods](experiments_IMS/METHODS.md)
- [Model development notebook](06_IMS_Model_Development.ipynb) and [benchmark methods](experiments_IMS/BATCH_B_METHODS.md)
- [Robustness and explainability notebook](07_IMS_Robustness_Explainability.ipynb) and [Batch C verification](experiments_IMS/batch_c/verification.json)

### Replay the frozen IMS benchmark

Use Python 3.13.5 and the existing `.venv_fd004_dl` interpreter described above. The recorded environment used PyTorch 2.8.0+cu126, CUDA runtime 12.6, XGBoost 3.1.2 and scikit-learn 1.6.1. Select the `fd004_dl` kernel in Jupyter or VS Code, or point the editor directly at `.venv_fd004_dl/Scripts/python.exe`. From the repo root, register it if needed.

```powershell
.\.venv_fd004_dl\Scripts\python.exe -m ipykernel install --user --name fd004_dl --display-name "Python (FD004 GPU)"
.\.venv_fd004_dl\Scripts\python.exe -B experiments_IMS/evaluate_ims.py --verify-only
```

The three notebooks open from the repository root. For an external display kernel starting outside the clone, set `IMS_PROJECT_ROOT` to the clone path for the model and robustness notebooks. The existing project-local kernel can locate them from its environment. Raw recordings are unnecessary for verifying the frozen IMS benchmark or viewing Batch C. The repository retains all 18 compact fold NPZ inputs, 36 trained checkpoints, archived predictions and the three Batch C prediction archives for hash-verified replay. The environment metadata uses a project-relative interpreter path in this publication copy. Original scientific manifests and their hashed model and data inputs are preserved.

### Rebuild IMS in a scratch checkout

Download the source archives from the [NASA IMS Bearings catalog](https://data.nasa.gov/dataset/ims-bearings). Place the three RAR files in `IMS/`. Use an archive utility with RAR support to extract under `IMS/extracted/` while retaining these paths.

| Archive | Directory containing the timestamped files |
|---|---|
| `1st_test.rar` | `IMS/extracted/1st_test/` |
| `2nd_test.rar` | `IMS/extracted/2nd_test/` |
| `3rd_test.rar` | `IMS/extracted/4th_test/txt/` |

Run the following commands in order from the scratch checkout. The extractor and prep scripts regenerate the untracked extraction caches and published fold arrays. For independent training, use a clean experiment output tree in the scratch checkout by moving its archived `experiments_IMS/models`, `results`, `configuration` and `batch_c` directories aside first. Keep the research checkout intact. For a fresh robustness run using the shipped frozen artifacts, move aside only `experiments_IMS/batch_c` and run the last two commands. The model training and scoring drivers write new results. CUDA is needed to reproduce the recorded training configuration, and new fits or serialization can differ from the archived hashes.

```powershell
.\.venv_fd004_dl\Scripts\python.exe -B experiments_IMS/extract_ims.py
.\.venv_fd004_dl\Scripts\python.exe -B experiments_IMS/prepare_ims.py
.\.venv_fd004_dl\Scripts\python.exe -B experiments_IMS/train_ims.py
.\.venv_fd004_dl\Scripts\python.exe -B experiments_IMS/evaluate_ims.py
.\.venv_fd004_dl\Scripts\python.exe -B experiments_IMS/run_batch_c.py
.\.venv_fd004_dl\Scripts\python.exe -B experiments_IMS/summarize_batch_c.py
```

A newly trained benchmark has a different historical inventory, so the publication-only archival comparison in the summarizer needs the corresponding new run's inventory. For exact audit and comparison use the shipped artifacts. FD004 generated NumPy arrays are locally regenerated from the original NASA distribution as documented above. Raw archives, waveform recordings, temporary extraction checkpoints and local Python environments remain outside Git.

## Predictive Maintenance Analytics (Batch D)

The Streamlit application supports frozen-model inference, benchmark replay, validated CSV uploads, robustness scenarios, explainability, and research comparisons for FD004 and IMS Bearing. The public deployment runs on Streamlit Community Cloud.

- [Launch the live application](https://predictive-maintenance-analytics-ansh.streamlit.app/)
- [Application setup and launch](app/README.md)
- [Application guide](app/APPLICATION_GUIDE.md)
- [Faculty demonstration guide](app/FACULTY_DEMO_GUIDE.md)
- [Verification report](app/APPLICATION_VERIFICATION.json)

![Predict and Monitor dashboard](app/screenshots/fd004.jpg)
