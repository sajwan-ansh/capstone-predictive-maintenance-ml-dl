# IMS Bearing | Batch A preprocessing

**Research project:** A Comparative Evaluation of Machine Learning and Deep Learning Frameworks for Robust and Explainable Predictive Maintenance

**Batch date:** 4 December 2026

## Source coverage and labels

The local copy contains three compressed archives and a 400,443-byte readme. Extraction preserved the original archives. The third archive contains the directory 4th_test/txt. The three runs contain four bearing positions each, for 12 run-specific bearing trajectories. All four bearings in each experiment shared a shaft. [Acquisition and channel mappings](experiments_IMS/METHODS.md)

| Run | Archive bytes | Extracted recording bytes | Archived recordings | Documented recordings | Documented span (h) | Archived span (h) | Documented terminal defects |
|---|---:|---:|---:|---:|---:|---:|---|
| Set 1 | 366,567,310 | 2,477,767,237 | 2,156 | 2,156 | 827.559 | 827.559 | B3 inner race, B4 roller element |
| Set 2 | 85,581,092 | 544,618,480 | 984 | 984 | 163.833 | 163.833 | B1 outer race |
| Set 3 | 609,047,134 | 3,502,648,779 | 6,324 | 4,448 | 753.570 | 1,073.253 | B3 outer race |

The Set 3 endpoint is 2004-04-04 19:01:57, present in the archive at the documented 4,448-record cutoff. The archive continues through 2004-04-18 02:42:55. The 1,876 later files receive full feature extraction and quality checks. They have no primary RUL labels. The trained-task target is the uncapped calendar-hour difference from a snapshot to the readme endpoint. The endpoint is an observable proxy for experiment termination. Exact defect onset, exact physical failure time, and shaft operating time during recording gaps remain unknown. Eight bearings have no documented failure and contribute feature data only. [Dataset inspection](processed_IMS/dataset_inspection.csv)

## Feature and evaluation design

Each snapshot has 20,480 samples per channel at the readme's nominal 20 kHz. Set 1 has eight channels, grouped as two per bearing. Sets 2 and 3 have four channels, one per bearing. The feature table has 23 vibration features per channel and per bearing. Channel-level statistics are averaged across available axes at the bearing level. The retained channel table supports later sensitivity analysis of directional effects. [Feature definitions and numerical safeguards](experiments_IMS/METHODS.md)

Each history contains seven consecutive eligible recordings. A gap above 15 minutes resets the available history. Insufficient histories are dropped, and the last timestamp anchors the target. Time-major flattened arrays serve RF and XGBoost. Sequential arrays serve LSTM and GRU. The two forms contain the same normalized values.

Use three outer leave-one-experiment-out tests and two run-level inner validation directions per test. The single-run inner fits and two-run outer refits each have their own selector and standardizer. Feature priority, near-constant thresholds, and Pearson redundancy filtering are fixed. Fitting uses unique snapshot rows exclusively from the designated fitting runs. Full-data EDA is descriptive and cannot be used for tuning against an outer holdout. [Partition configuration](experiments_IMS/partition_configuration.json)

## Scope and readiness criteria

Batch A prepares the supervised benchmark and verifies the preprocessing artifacts. Batch B should evaluate the documented endpoint proxy under the grouped protocol. Three independent runs limit inference about generalization. The early cadence variation, differences in failure type, and changes in sensor orientation or count limit comparability. A verified Set 3 terminal failure timestamp would support a separately declared endpoint-sensitivity study. The archived extension alone does not establish such a timestamp. No IMS or FD004 training is performed in this batch.

## Exploratory findings

All runs have a 10-minute median recording interval. Set 2 has exactly 983 ten-minute intervals. Set 1 contains 1,962 ten-minute intervals, 145 five-minute intervals and 24 gaps over 15 minutes, with the largest gap spanning approximately 148.43 hours. The nominal cadence description omits the additional observed five-minute intervals. The full Set 3 archive has four gaps over 15 minutes and a maximum gap of approximately 7.53 hours. The calendar-time RUL distribution reflects these gaps and differs substantially in scale across runs. The median endpoint RUL is 245.44 h in Set 1, 81.92 h in Set 2 and 371.58 h in the documented Set 3 range. [Coverage and target distributions](experiments_IMS/figures/coverage_and_rul.png)

| Trajectory | RMS first to last decile median | Excess kurtosis first to last decile median | Spectral centroid first to last decile median (Hz) | Spearman RMS vs. RUL |
|---|---:|---:|---:|---:|
| Set 1 B3 | 0.1331 to 0.1788 | 0.485 to 3.228 | 4,738 to 4,450 | -0.805 |
| Set 1 B4 | 0.1145 to 0.1757 | 1.138 to 1.342 | 3,911 to 3,928 | -0.781 |
| Set 2 B1 | 0.0777 to 0.1796 | 0.448 to 1.072 | 3,058 to 3,507 | -0.812 |
| Set 3 B3 | 0.0665 to 0.0689 | 0.171 to 0.106 | 3,390 to 3,450 | -0.528 |

RMS is higher in the last decile of all four documented trajectories. The smallest such change occurs in Set 3. Impulsiveness and spectral redistribution vary by trajectory. Set 1 B3 shows the strongest kurtosis change and a lower terminal-decile spectral centroid. Set 2 B1 shows a higher terminal-decile spectral centroid and a decrease in 2–4 kHz power share. Set 1 B3 and B4 show an increase in that band. The different shifts support per-run reporting. Neither rank association nor feature variability establishes a transferable degradation pattern with only three physical trials. [Trajectories](experiments_IMS/figures/failure_trajectories.png) · [Within-trajectory RUL associations](experiments_IMS/figures/feature_rul_associations.png) · [Descriptive statistics](experiments_IMS/feature_descriptive_statistics.csv)

Raw distributions show between-trajectory level and dispersion differences. The pooled feature correlation matrix describes overall co-movement. Fold-local redundancy decisions differ with the fitting groups, which demonstrates the importance of preserving fit-specific feature order and parameter files. [Distributions](experiments_IMS/figures/feature_distributions.png) · [Correlation matrix](experiments_IMS/figures/feature_correlations.png) · [Set 3 archive extension](experiments_IMS/figures/set3_archive_extension.png)

Set 3 B3 reaches a maximum RMS of 0.0743 in the documented range and 0.7588 in the archive extension. The larger excursion occurs well after the documented cutoff. This makes endpoint provenance material to any conclusions about advanced degradation in Set 3. The excursion alone cannot date or confirm a physical failure.

## Completed outputs and verification

All 9,464 timestamped recordings were readable and correctly dimensioned. The audit found zero missing or infinite values, corrupted files, duplicate timestamps, exact or numeric duplicate recordings, invalid timestamps, constant channels, zero-power channels or nonfinite feature rows. Timestamp order was increasing within each filename-sorted run. [Per-recording audit](processed_IMS/recording_audit.csv) · [Interval counts](processed_IMS/interval_frequencies.csv)

The outputs contain 46,480 channel rows, 37,856 bearing rows, 9,744 eligible RUL rows and 9,428 distinct historical windows. Each source feature row contains 23 vibration statistics. Set 1 contributes 2,013 windows per documented bearing, Set 2 contributes 978 and Set 3 contributes 4,424. Median history span is 60 minutes for all trajectories. The range is 27.82 to 60 minutes for Set 1 and 52.38 to 60 minutes for Set 3. Set 2 is uniformly 60 minutes.

| Outer test | Fit windows | Test windows | Retained features | Sequential test shape | Flat test shape | Features removed from the 23 candidates |
|---|---:|---:|---:|---|---|---|
| Set 1 | 5,402 | 4,026 | 19 | (4,026, 7, 19) | (4,026, 133) | std, peak_to_peak, clearance_factor, signal_energy |
| Set 2 | 8,450 | 978 | 22 | (978, 7, 22) | (978, 154) | impulse_factor |
| Set 3 | 5,004 | 4,424 | 22 | (4,424, 7, 22) | (4,424, 154) | clearance_factor |

The inner folds retain 18 to 21 features. The dimension and selection tables enumerate all nine fitted preprocessors and the corresponding arrays. Exact feature order, fitting snapshot fingerprints, and normalization parameters are stored within each fold. [Dimensions](processed_IMS/model_dimensions.csv) · [Feature selection](processed_IMS/feature_selection.csv) · [Model-ready files](processed_IMS/model_ready/)

The verifier reloaded 18 partition files and 65,996 window instances across folds. It replayed feature order and parameter fitting, reconstructed the data from the same-run and same-bearing histories, checked target alignment against the documented endpoint, and confirmed experiment isolation, chronological order, finite values, and exact equivalence of flattened and sequential inputs. A known-frequency sinusoid and a zero input separately checked the spectral definitions and zero handling. The notebook ran in the existing Anaconda-derived CUDA environment, with preprocessing on CPU. Batch B can start with the verified artifacts for the documented-endpoint benchmark. No training ran and no changes were pushed. [Verification report](processed_IMS/verification.json) · [Executed notebook](05_IMS_Preprocessing.ipynb)

# IMS Bearing | Batch B model development and evaluation

## Setup and frozen choices

Batch B replayed the Batch A integrity checks on all 18 partitions. Models use the existing seven-snapshot inputs, fold-specific feature selection and scaler parameters, and documented endpoint-hour targets. Random Forest and XGBoost trained on CPU. All LSTM and GRU runs used the existing PyTorch 2.8.0 CUDA 12.6 environment on an NVIDIA GeForce RTX 4050 Laptop GPU. The benchmark uses seed 42 as its declared primary run, with separate retraining at seeds 43 and 44 for each fitted family and outer fold. No FD004 training or publishing was performed. [Benchmark methods](experiments_IMS/BATCH_B_METHODS.md) · [Environment](experiments_IMS/configuration/batch_b_environment.json)

| Outer test | RF trees / depth / minimum leaf | XGBoost depth / learning rate / child weight / rounds | LSTM learning rate / epochs | GRU learning rate / epochs |
|---|---|---|---|---|
| Set 1 | 80 / 12 / 2 | 3 / 0.05 / 3 / 24 | 0.001 / 11 | 0.001 / 11 |
| Set 2 | 80 / 12 / 2 | 5 / 0.10 / 6 / 1 | 0.0003 / 1 | 0.0003 / 1 |
| Set 3 | 80 / 12 / 2 | 5 / 0.05 / 3 / 22 | 0.0003 / 6 | 0.0003 / 16 |

The two inner validation runs received equal weight when selecting each candidate. The Set 2 outer fold's one-round and one-epoch budgets follow the prespecified inner selection rule. Every candidate score was retained. All three configuration and checkpoint manifests were verified before outer scoring. [Candidate selection](experiments_IMS/results/inner/candidate_selection.csv) · [Freeze manifests and plan](experiments_IMS/configuration/) · [Outer checkpoints and inner XGBoost archives](experiments_IMS/models/)

## Outer benchmark results

Primary seed 42 RMSE in hours is shown below. Each pooled result gives equal weight to windows. Each balanced result gives equal weight to experiments.

| Method | Set 1 | Set 2 | Set 3 | Pooled | Experiment-balanced |
|---|---:|---:|---:|---:|---:|
| Mean | 234.47 | 272.91 | 241.04 | 241.79 | 249.47 |
| Median | 236.71 | 239.99 | 285.87 | 261.25 | 254.19 |
| Age | 121.66 | 626.73 | 137.71 | 236.57 | 295.37 |
| Random Forest | 282.06 | 514.94 | 278.86 | 313.00 | 358.62 |
| XGBoost | 280.39 | 260.81 | 285.70 | 280.94 | 275.63 |
| LSTM | 351.27 | 189.33 | 311.03 | 319.07 | 283.88 |
| GRU | 292.03 | 124.67 | 228.71 | 250.15 | 215.14 |

The age baseline has the lowest pooled RMSE and MAE (158.18 h). Its high error on Set 2 illustrates the sensitivity of development-based age estimates to shorter lifetimes. The GRU has the lowest experiment-balanced RMSE and MAE (176.41 h) and the lowest balanced asymmetric penalty (0.98). Every trained model has negative per-fold R squared in every outer test, indicating limited absolute RUL transfer under this protocol. The age baseline achieves positive R squared in Sets 1 and 3 and -176.41 in the much shorter Set 2. These rankings belong to the stated aggregation and endpoint definition. [Fold metrics](experiments_IMS/results/outer/fold_metrics.csv) · [Pooled metrics](experiments_IMS/results/outer/pooled_metrics.csv) · [Balanced metrics](experiments_IMS/results/outer/experiment_balanced_metrics.csv) · [Model comparison](experiments_IMS/figures/batch_b/model_comparison.png)

| Method | Set 1 B3 RMSE (h) | Set 1 B4 RMSE (h) | Set 2 B1 RMSE (h) | Set 3 B3 RMSE (h) |
|---|---:|---:|---:|---:|
| Mean | 234.47 | 234.47 | 272.91 | 241.04 |
| Median | 236.71 | 236.71 | 239.99 | 285.87 |
| Age | 121.66 | 121.66 | 626.73 | 137.71 |
| Random Forest | 281.24 | 282.88 | 514.94 | 278.86 |
| XGBoost | 286.39 | 274.27 | 260.81 | 285.70 |
| LSTM | 348.36 | 354.16 | 189.33 | 311.03 |
| GRU | 294.03 | 290.02 | 124.67 | 228.71 |

The Set 1 baselines coincide across bearings because the bearing trajectories share the recording clock and endpoint. The bearing-level table records timestamps and sample counts through its paired prediction files, and the metrics table provides all requested evaluation measures. [Bearing metrics](experiments_IMS/results/outer/bearing_metrics.csv)

## Seed sensitivity and error analysis

The seed 42–44 mean and sample standard deviation of experiment-balanced RMSE were 362.83 ± 5.64 h for RF, 275.63 ± 0.00 h for XGBoost, 294.00 ± 8.88 h for LSTM, and 224.52 ± 10.30 h for GRU. The configured XGBoost candidates use full row and column sampling and produced identical outer predictions across these seeds. GRU sensitivity varied by experiment, with a Set 1 seed standard deviation of 56.55 h and a Set 3 standard deviation of 7.60 h. GRU's Set 2 RMSE ranged from 124.67 to 183.96 h. [Individual seed metrics](experiments_IMS/results/outer/seed_metrics.csv) · [Seed summaries](experiments_IMS/results/outer/seed_summary.csv) · [Seed figure](experiments_IMS/figures/batch_b/seed_sensitivity.png)

Compared on the same windows, GRU reduced mean absolute error against the age baseline by 506.38 h on Set 2. The age baseline had lower mean absolute error by 120.74 h on Set 1 and 81.31 h on Set 3. RF produced the largest overestimation, predicting 685.60 h with 27.33 h remaining for Set 2 B1. Set 2 contributes 978 windows to the near stage only because that fold's development-derived stage thresholds exceed the shorter held-out trajectory's remaining times. In Set 1, LSTM had the lowest near-stage MAE (35.14 h) and age had the lowest far-stage MAE (160.72 h). Stage conclusions are conditional on the fixed development-derived thresholds and observed coverage. [Paired errors](experiments_IMS/results/outer/paired_errors.csv) · [Stage metrics](experiments_IMS/results/outer/stage_metrics.csv) · [Extreme errors](experiments_IMS/results/outer/extreme_overestimation.csv) · [Predictions and residual distributions](experiments_IMS/figures/batch_b/predictions_and_residuals.png)

## Computational efficiency

Seed 42 values below are ranges over the three outer folds. CPU latency is the median of 15 measured calls per fold for an in-memory batch of 128 windows. Saved sizes use decimal units.

| Method | Training device | Fit wall time (s) | CPU latency (ms/128 windows) | Checkpoint size | Recurrent parameters |
|---|---|---:|---:|---:|---:|
| Random Forest | CPU | 11.37–15.76 | 14.10–25.84 | 2.18–3.20 MB | — |
| XGBoost | CPU | 0.084–0.149 | 0.324–0.365 | 3.35–42.05 kB | — |
| LSTM | CUDA | 0.158–1.299 | 1.154–2.087 | 89.88–92.95 kB | 21,825–22,593 |
| GRU | CUDA | 0.197–2.620 | 1.244–1.816 | 68.11–70.41 kB | 16,385–16,961 |

These timing ranges reflect different fitting workloads, budgets and input dimensions. They describe the tested configuration and host. [Per-fit efficiency measurements](experiments_IMS/results/outer/efficiency.csv)

## Verification, notebook and readiness

All three genuine freeze manifests reside in experiments_IMS/configuration. Notebook project-root resolution was corrected to support a kernel working directory outside the project. The expected filenames are set1_freeze.json, set2_freeze.json and set3_freeze.json, with literal underscores. The completed training was reused. No freeze manifests were substituted or regenerated for the notebook fix.

The verifier checked 102 entries across the freeze manifests, reloaded all 36 final trained checkpoints and reproduced 141,420 prediction rows, including the baseline rows. It separately recomputed fold, bearing, pooled and balanced metrics. The archived inner validation predictions and scores were also verified for 18 XGBoost candidates. [Model-development notebook](06_IMS_Model_Development.ipynb) · [Verification](experiments_IMS/results/outer/verification.json)

The frozen Batch B artifacts are ready for IMS Batch C robustness and explainability analysis. The sample of three experiments limits generalization and supports descriptive comparisons. The shared rig, overlapping windows, unequal experiment durations and Set 3 endpoint discrepancy remain central to interpretation.

**Kernel compatibility verified.** Anaconda base lacks PyTorch. The notebook now runs the verifier through the project's existing .venv_fd004_dl interpreter even when its display kernel starts in Anaconda base. The model artifacts and experimental outputs were reused for read-only verification. [Kernel setup and command](experiments_IMS/BATCH_B_METHODS.md)

# IMS Bearing | Batch C robustness, explainability and cross-dataset comparison

IMS-24 through IMS-34 are complete. Batch C reused all 36 frozen checkpoints and three held-out experiments. The study evaluated normalized feature-space noise, feature imputation, reduced histories, Set 1 acquisition-axis loss, stage-dependent errors, development trajectory shifts, native XGBoost TreeSHAP and held-out feature vulnerability. It included seeds 42–44 for robustness and five paired perturbation seeds. GRU retained the lowest experiment-balanced RMSE at every primary severity. Five-feature imputation reordered LSTM and XGBoost. The largest observed positive error was 658.27 hours for RF on Set 2 B1. All trained models retained negative clean full-fold R² across the three runs.

Verification reloaded Batch A partitions and Batch B checkpoints, checked input hashes and all clean anchors, and independently recalculated 7,284 metric rows from 3,852 prediction vectors containing 16,145,424 prediction values. It separately recalculated 147 stage metric rows and verified feature masks, XGBoost contribution additivity, all seven FD004 clean method summaries, output tables and figure files. Random Forest SHAP was unavailable in the existing environment. All six notebook code cells executed successfully from outside the project under both the CUDA-derived project kernel and Anaconda base.

Batch D can use the existing frozen artifacts and documented dataset-specific input, unit and endpoint conventions. No retraining, dependency installation or publishing was performed. [Batch C notebook](07_IMS_Robustness_Explainability.ipynb) · [Research report](RESEARCH_REPORT_IMS.md) · [Cross-dataset comparison](CROSS_DATASET_COMPARISON.md) · [Verification](experiments_IMS/batch_c/verification.json)
