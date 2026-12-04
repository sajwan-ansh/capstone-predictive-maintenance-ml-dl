# IMS Bearing robustness and explainability

*A Comparative Evaluation of Machine Learning and Deep Learning Frameworks for Robust and Explainable Predictive Maintenance*

## Protocol and coverage

IMS-24 through IMS-34 reused the three frozen outer leave-one-experiment-out folds, their fitted scalers and feature ordering, and all 36 RF, XGBoost, LSTM and GRU checkpoints. Training seed 42 is primary. Seeds 43 and 44 supplement robustness and vulnerability analyses. The 9,428 test windows cover four documented failure trajectories in three independent experiments. Sets 1, 2 and 3 contribute 4,026, 978 and 4,424 windows. The response remains calendar hours until the documented recording endpoint. Physical failure time and degradation onset are unknown. The Set 3 archive extension is excluded from the labeled benchmark.

The frozen plan uses five intervention seeds (42–46). Within a fold, all families and training seeds receive equivalent features in either flattened time-major or sequential form. Gaussian SDs are 0, 0.05, 0.10, 0.20 and 0.30. Noise is generated once per normalized snapshot and feature, with the same draw scaled across severities. Histories use a common index into those snapshots, preserving identical perturbations for shared observations. This intervention represents extracted-feature noise on a standardized scale. Waveform contamination could alter several extracted features jointly and is outside this intervention.

Missing-feature counts are 0, 1, 3 and 5 extracted features. Masks are nested within each fold and seed, and their feature names reflect the fold-local order. Normalized zero represents the development mean for the extracted feature. It preserves dimensions and can alter dependence across features. A separate Set 1 analysis reconstructs bearing features from the remaining observed axis, one axis position at a time, using the original two-axis scaler and feature selector. Both axes were recorded for Set 1. Set 2 and Set 3 have one channel per bearing, so the saved channel summaries provide no observed surviving axis for those runs. The Set 1 intervention models loss of an acquisition axis and the specified handling of the surviving axis.

History lengths are 1, 3, 5 and 7 snapshots on the same cohort. The oldest observed snapshot in each retained suffix is repeated to restore seven positions. Synthetic repetition can shift the input distribution. Each clean anchor (zero noise, no imputation, full history) reproduced the corresponding saved Batch B predictions. [Frozen plan](experiments_IMS/batch_c/configuration/plan.json) · [Prediction indexes and masks](experiments_IMS/batch_c/configuration/)

## Robustness results

Seed 42 results are arithmetic means of per-experiment RMSE in hours. The ± values are sample standard deviations over five perturbation seeds. The one-snapshot condition is deterministic. Equal experiment weight preserves the influence of short Set 2. Percentage changes in the CSVs average ratios calculated within each experiment. They can differ from percentages calculated directly from the balanced RMSE columns.

| Trained model | Clean | Gaussian SD 0.30 | Five features imputed | One snapshot |
|---|---:|---:|---:|---:|
| Random Forest | 358.62 | 320.63 ± 1.64 | 403.99 ± 40.80 | 362.16 |
| XGBoost | 275.63 | 263.56 ± 0.56 | 288.26 ± 16.42 | 275.62 |
| LSTM | 283.88 | 284.13 ± 0.32 | 283.28 ± 26.94 | 286.35 |
| GRU | 215.14 | 215.60 ± 0.27 | 250.55 ± 27.66 | 217.07 |

At SD 0.30, GRU retained the best balanced RMSE and MAE (176.75 h). RF and XGBoost had lower mean fold-relative RMSE by 10.08% and 4.18%. RF improved within all three folds at this severity, while XGBoost worsened on Set 2. A frozen model can benefit from a specific perturbation on observed samples, including through changes to its existing bias. This evidence cannot establish a general benefit from adding noise. The full trained-model order stayed constant across noise levels.

Five-feature imputation increased GRU's mean fold-relative RMSE and MAE by 19.58% and 19.91%. GRU still had the lowest balanced RMSE and MAE (207.89 h), and LSTM moved ahead of XGBoost by mean RMSE. XGBoost led this condition on Set 1, while GRU led Sets 2 and 3. Under the two Set 1 acquisition-axis interventions, RF RMSE changed by −11.34% and +10.62% with axis positions 1 and 2 retained, respectively. The other models varied between −3.32% and +2.24% across the two interventions. Both direction and intervention definition matter.

The balanced ranking was unchanged for all history lengths. At one snapshot, mean fold-relative RMSE changes ranged from −0.01% for XGBoost to +1.18% for RF. GRU's mean fold-relative MAE increased by 0.79%. The frozen seven-snapshot benchmark offers only a short time context, so this experiment supports a limited claim about the effect of replacing its oldest inputs. [Balanced metrics](experiments_IMS/batch_c/results/robustness_balanced.csv) · [Per-experiment and bearing metrics](experiments_IMS/batch_c/results/robustness_per_fold_and_bearing.csv) · [Figures](experiments_IMS/batch_c/figures/)

## Endpoint proximity and prediction risk

Retrospective stage uses actual RUL divided by experiment duration from first acquisition to the documented endpoint. The remaining fractions define late (≤1/3), intermediate (>1/3 to ≤2/3), and early (>2/3). The predictor receives none of this grouping information. Early, intermediate and late counts were 488/357/1,168 for each Set 1 bearing, 322/328/328 for Set 2 B1 and 1,502/1,426/1,496 for Set 3 B3. Stages are proximity bands rather than independently measured physical damage states.

The maximum positive error was **658.27 h** for RF at Set 2 B1 on 2004-02-18 03:02:39, with 27.33 h actual and 685.60 h predicted. GRU underpredicted early on Set 1 and Set 3 by 525.68 h and 310.89 h on average. On shorter Set 2 it overpredicted on average in every stage. Late GRU MAE varied from 66.19 h in Set 1 to 196.94 h in Set 3, where the mean signed error was +196.94 h. Late-stage risk therefore depended on the held-out trajectory. Set 1's inner-race and roller-element defects share acquisition times and endpoint; their distinct model residuals remain within one dependent experiment. Late GRU MAE was 69.54 h for the inner-race trajectory and 62.83 h for the roller-element trajectory. The corresponding LSTM MAEs were 91.98 h and 96.00 h, reversing the bearing order. Set 2 and Set 3 both have documented outer-race defects, yet differ in duration and residual behavior. The asymmetric IMS penalty divides absolute error by the fitting median and doubles the cost of overprediction. [Stage metrics by bearing](experiments_IMS/batch_c/results/stage_bearing_metrics.csv) · [Extreme errors](experiments_IMS/batch_c/results/extreme_overestimation.csv)

## Explanation, sensitivity and intervention

Primary attribution circularly shifts one feature along each grouped development bearing trajectory for the frozen outer-refit model. It uses five seeded nonzero offsets. All lags are reconstructed from the shifted series and assessed together. Development data were used to fit these checkpoints, so attribution describes model reliance on those data. A shift preserves sorted trajectory membership and feature marginals while disrupting time alignment and multivariate relationships. Feature importance uses mean change in RMSE, with changes in MAE and mean absolute prediction also reported. Within-fold rank percentiles are averaged only across folds selecting the feature.

| Model | Highest mean rank percentiles | Fold coverage in the same order |
|---|---|---|
| RF | 8–10 kHz power share, peak-to-peak, 2–4 kHz power share | 3, 2, 3 |
| XGBoost | 8–10 kHz power share, peak-to-peak, shape factor | 3, 2, 3 |
| LSTM | Standard deviation, RMS, maximum absolute amplitude | 2, 3, 3 |
| GRU | Kurtosis, impulse factor, standard deviation | 3, 2, 2 |

The average GRU kurtosis shift increased development RMSE by 44.48 h. The RF 8–10 kHz shift increased RMSE by 75.16 h on average across its three folds. Between-fold rank correlations on shared selected features ranged from −0.44 to +0.65. Between-model agreement ranged from −0.20 to +0.98. These scores reflect predictive sensitivity under specified data transformations. They cannot establish a causal defect mechanism.

Native XGBoost TreeSHAP analyzed 2,048 development windows, up to 256 per bearing trajectory in each fold. Signed contributions were summed across lags before taking absolute magnitudes and averaging equally over sampled trajectories. Both flat and aggregated contributions reconstructed the raw margins, prior to nonnegative clipping. Leading features were RMS (104.95 h) in Set 1's outer fold, peak-to-peak (8.52 h) in Set 2's, and shape factor (86.95 h) in Set 3's. SHAP versus shift rank correlations were +0.96 to +1.00 across folds. SHAP versus held-out zero-imputation correlations ranged from −0.15 to +0.57. Across all models, shift versus zero-imputation correlations ranged from −0.35 to +0.64. Differences combine changes in cohort and intervention. The project environment has no SHAP package for Random Forest; its circular-shift and held-out zero-imputation analyses are complete. [Feature rankings](experiments_IMS/batch_c/results/feature_importance_summary.csv) · [TreeSHAP](experiments_IMS/batch_c/results/treeshap_feature_importance.csv) · [Agreement](experiments_IMS/batch_c/results/importance_rank_agreement.csv)

## Stability, efficiency and research conclusions

All four trained models had negative clean R² on each complete held-out IMS experiment. In clean results, the age baseline led pooled RMSE at 236.57 h, and the GRU led balanced RMSE at 215.14 h. The best balanced baseline, Mean, reached 249.47 h. Under SD 0.30, balanced RMSE across training seeds was 225.14 ± 10.56 h for GRU, 294.06 ± 8.74 h for LSTM, 323.83 ± 3.76 h for RF and 263.56 ± 0.00 h for XGBoost. Within each training seed this calculation first averages across perturbation seeds. At five imputed features the seed-42 paired LSTM-minus-GRU RMSE gap ranged from +3.13 to +81.61 h across the five shared masks. The four trajectories, five perturbation draws and three training seeds provide descriptive stability checks. Three physical experiments, dependent bearings and overlapping windows preclude independent-window inference or broad significance claims.

The existing IMS seed-42 CPU inference timings report median latency per batch of 128 windows. XGBoost took 0.32–0.37 ms, GRU 1.24–2.09 ms, LSTM 1.15–2.09 ms and RF 14.10–25.84 ms. XGBoost checkpoints were 3.35–42.05 kB, GRU 68.11–70.41 kB, LSTM 89.88–92.95 kB and RF 2.18–3.20 MB. The faster model had higher clean balanced RMSE than GRU. Latency excludes data preparation and describes a specific workstation, batch size and runtime. FD004 produces different trade-offs under its own validation timing protocol.

The comparisons support reporting baseline performance, aggregation, intervention and model family together. For a unified application, these results support displaying units, experimental endpoint provenance and clean versus perturbed performance separately. Low error in one aggregate, a high importance rank, and resilience to one perturbation answer different questions. Evidence of absolute RUL transfer in IMS remains weak. The study covers two machinery settings with different protocols, which limits industrial generalization. [Cross-dataset analysis](CROSS_DATASET_COMPARISON.md) · [Paired gaps](experiments_IMS/batch_c/results/paired_model_gaps.csv) · [Training-seed stability](experiments_IMS/batch_c/results/training_seed_stability.csv)

## Reproduction and verification

From the project root, invoke the frozen-inference runner and the summarizer using the existing environment. The runner commits and hashes each completed fold and skips folds with intact completion manifests. The summarizer independently calculates metrics from prediction vectors and regenerates only Batch C tables and figures.

```powershell
.\.venv_fd004_dl\Scripts\python.exe -B experiments_IMS/run_batch_c.py
.\.venv_fd004_dl\Scripts\python.exe -B experiments_IMS/summarize_batch_c.py
```

The notebook reads the verified results and checks output hashes. Use the existing project CUDA kernel, or Anaconda base for display. If an external base kernel starts outside the project, supply the project directory in `IMS_PROJECT_ROOT`. Prediction index rows name vectors in the corresponding per-fold NPZ archives and identify the sample table through the scope column. Shipped artifacts include numerical tables, sample-aligned predictions, feature masks, and PNG and PDF figures. [Notebook](07_IMS_Robustness_Explainability.ipynb) · [Verification](experiments_IMS/batch_c/verification.json)
