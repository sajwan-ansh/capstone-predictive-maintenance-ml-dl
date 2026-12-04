# A Comparative Evaluation of Machine Learning and Deep Learning Frameworks for Robust and Explainable Predictive Maintenance

## FD004 final benchmark, robustness, and explainability

### Model selection and protocol

The original LSTM fitting MSE declined from 3,270.85 at its selected first epoch to 1,441.97 at epoch 8. Validation RMSE increased from 57.71 to 60.72 cycles over the same period. The original GRU reached 55.35 cycles at epoch 3 and finished at 58.91 cycles at epoch 10, while fitting MSE fell from 2,393.74 to 1,516.92. The divergence is consistent with reduced validation generalization after the selected checkpoints. The histories do not identify its cause.

One additional Adam learning rate, 0.0003, was evaluated per architecture on the existing fitting and validation partitions. The alternative LSTM reached 56.98 cycles at epoch 2 and replaced the 0.001 candidate for the official benchmark. The alternative GRU reached 55.70 cycles at epoch 6, so the original GRU was retained. Architecture, batch size, seed, and patience were held constant. The candidate rule was lowest clipped validation RMSE within each architecture. The selected artifacts and SHA-256 hashes were written before the official test inputs and labels were loaded. All benchmark analyses used this frozen configuration. [Selection table](results/learning_rate_selection.csv) · [Frozen configuration](configuration/frozen_models.json)

### Final benchmark and uncertainty

The benchmark used one terminal window from each of 248 official FD004 engines and uncapped reference RUL. All methods received the same engine cohort. Predictions were clipped below at zero. Paired 95% percentile bootstrap intervals used 5,000 replicates with seed 42. Each replicate sampled the same engine indices for all methods. The intervals describe engine-sampling variability for the already fitted models.

| Method | RMSE [95% interval] | MAE [95% interval] | R² | NASA score | Mean NASA | Bias | Overestimate | Max overestimate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 35.67 [32.03, 39.40] | 26.05 [23.09, 29.15] | 0.572 | 391,680 | 1,579.4 | +12.39 | 64.52% | 124.08 |
| Random Forest | 39.26 [35.38, 43.17] | 28.88 [25.65, 32.23] | 0.482 | 392,029 | 1,580.8 | +17.95 | 72.18% | 113.23 |
| GRU | 39.72 [35.36, 43.96] | 28.79 [25.52, 32.19] | 0.469 | 1,966,670 | 7,930.1 | +16.29 | 67.74% | 141.51 |
| LSTM | 41.21 [36.90, 45.39] | 29.88 [26.44, 33.41] | 0.429 | 1,293,863 | 5,217.2 | +17.15 | 67.74% | 131.38 |
| Age baseline | 57.45 [53.50, 61.22] | 48.64 [44.79, 52.43] | −0.110 | 1,096,439 | 4,421.1 | +26.37 | 69.35% | 121.71 |
| Median baseline | 65.58 [61.22, 69.73] | 54.93 [50.49, 59.49] | −0.447 | 3,300,607 | 13,308.9 | +36.45 | 71.77% | 117.00 |
| Mean baseline | 72.22 [67.27, 76.80] | 60.36 [55.36, 65.24] | −0.754 | 9,822,054 | 39,605.1 | +47.36 | 77.02% | 127.91 |

RUL error quantities are in cycles. Bias is predicted minus actual RUL. XGBoost had lower RMSE than GRU, with a paired difference interval of [−6.69, −1.29] cycles, and lower RMSE than Random Forest, with an interval of [−6.27, −0.89]. The Random Forest–GRU RMSE interval [−3.38, 2.65] crossed zero. The Random Forest NASA score was within 0.09% of XGBoost's. GRU placed second on MAE, third on RMSE, and fifth on NASA score. The age baseline incurred less NASA penalty than either recurrent model despite higher RMSE. [Full benchmark metrics](results/official_benchmark_comparison.csv) · [Paired intervals](results/paired_bootstrap_model_differences.csv) · [Predictions](results/official_terminal_predictions.csv) · [Comparison figure](figures/official_model_comparison.pdf) · [Actual versus predicted](figures/official_actual_vs_predicted.pdf)

### Sensor robustness and history

Gaussian noise was sampled independently per observed normalized sensor reading, with standard deviations of 0, 0.05, 0.10, 0.20, and 0.30. Each terminal window was rebuilt after perturbing its observed suffix, including regeneration of repeated first-observation padding. The same draws were reused across models and scaled across noise levels. Each level used five seeds. Missing-channel trials used the same nested channel sets for all models within each seed. Entire selected channels were set to normalized zero, corresponding to regime-mean imputation. The intervals shown by the robustness figures are ±1 sample standard deviation across the five realizations. These standard deviations describe perturbation variability.

| Model | RMSE at 0.30 noise | Relative change | RMSE with five channels imputed | Relative change |
|---|---:|---:|---:|---:|
| XGBoost | 37.84 | +6.09% | 47.21 | +32.36% |
| Random Forest | 38.27 | −2.53% | 42.95 | +9.40% |
| LSTM | 41.15 | −0.14% | 41.27 | +0.16% |
| GRU | 38.53 | −3.00% | 51.77 | +30.35% |

XGBoost still had the lowest mean RMSE at 0.30 noise, although its mean NASA score rose 665.18%. GRU's mean RMSE fell at that level while its mean NASA score rose 102.10%. Random Forest had the lowest mean NASA score at 0.30 noise. LSTM had the lowest mean RMSE under five-channel imputation. Its MAE increased from 29.88 to 33.09 cycles. Negative changes indicate better aggregate scores under the tested realizations. They do not establish a general benefit from noise or sensor loss. [Noise outcomes](results/sensor_noise_summary.csv) · [Noise curves](figures/sensor_noise_robustness.pdf) · [Missing-channel outcomes](results/missing_sensor_summary.csv) · [Missing-channel figure](figures/missing_sensor_robustness.pdf)

History caps were 5, 10, 15, 20 and 30 cycles. The retained suffix was left-padded by repeating its first observation. Among the 237 engines with at least 30 cycles, capping history at five raised XGBoost RMSE from 34.26 to 63.54 and GRU RMSE from 38.80 to 59.90 cycles. LSTM had the lowest five-cycle RMSE at 42.70 cycles. Among the 11 naturally short engines, the mean baseline had RMSE 35.36 cycles and Random Forest led the trained models at 42.63 cycles. The subgroup is small and differs from the controlled cap cohort. [History results](results/limited_history_performance.csv) · [Naturally short engines](results/naturally_short_engines.csv) · [History figure](figures/limited_history_comparison.pdf)

| True terminal RUL | Engines | Lowest RMSE among trained models | Lowest RMSE across all methods |
|---|---:|---|---|
| 0–50 | 80 | XGBoost, 13.23 | XGBoost, 13.23 |
| >50–100 | 68 | XGBoost, 37.12 | XGBoost, 37.12 |
| >100–150 | 58 | XGBoost, 44.41 | Median baseline, 13.83 |
| >150 | 42 | Random Forest, 40.73 | Mean baseline, 37.75 |

The strongest NASA contributions for XGBoost and GRU came from engines 141 and 142, respectively. Their true RULs were 130 and 108 cycles, and their overestimates were 124.08 and 141.51 cycles. Those individual windows accounted for 62.50% and 71.09% of their model totals. Engine 57, with true RUL 97 cycles, accounted for 21.10% of Random Forest's penalty and 39.25% of LSTM's. Consequently, near-failure performance alone did not explain the asymmetrically weighted benchmark. The mean and median baselines concentrated more than 99% of their NASA penalties in the 0–50 bin. The bins stratify remaining life and do not identify physical failure modes. [RUL ranges](results/rul_range_performance.csv) · [Range figure](figures/rul_range_comparison.pdf) · [Extreme errors](results/extreme_errors_top10.csv) · [Per-engine contributions](results/engine_error_and_nasa_contributions.csv)

### Sensor attribution and vulnerability

For each of 17 channels, three seeded circular shifts were applied independently within each validation engine. Windows were reconstructed from the shifted trajectories so shared observations stayed consistent across overlapping windows. The shifts preserved the marginal values of each trajectory while altering time alignment and relationships with other sensors. Rankings used mean RMSE increase, with mean absolute change in predicted RUL reported separately.

Sensor 11 produced the largest RMSE increase for Random Forest (+18.49 cycles), XGBoost (+16.90), and LSTM (+4.04). GRU was most sensitive to sensor 4 (+5.84), with sensor 11 second (+4.96). Random Forest and XGBoost had rank agreement of Spearman ρ = 0.94. Exact XGBoost TreeSHAP on 256 seeded validation windows also ranked sensors 11, 4, and 9 first through third after signed contributions were summed over time by channel and then averaged in absolute value. TreeSHAP was supplemental for XGBoost using its native contribution interface. A Random Forest SHAP implementation was absent in the available environment. [Perturbation rankings](results/sensor_importance_comparison.csv) · [Importance figure](figures/sensor_importance_comparison.pdf) · [XGBoost TreeSHAP](results/xgboost_sensor_treeshap.csv)

Sensor 11 also yielded the largest official RMSE increase when zero-imputed for Random Forest (+14.04 cycles) and XGBoost (+17.00). Recurrent models were most vulnerable to imputing sensor 6, with changes of +10.75 cycles for LSTM and +6.99 for GRU. Across all 17 channels, rank correlations between validation shift importance and official ablation vulnerability were 0.08 for Random Forest, 0.15 for XGBoost, −0.72 for LSTM, and −0.24 for GRU. The comparison is descriptive because the cohort and intervention differ between analyses. These observations describe predictive sensitivity and are insufficient to identify causal physical mechanisms. [Sensor vulnerability results](results/sensor_importance_vs_vulnerability.csv)

### Comparative findings and limitations

- **Model family.** GRU led validation RMSE before the benchmark. XGBoost led clean official RMSE, MAE, and NASA score. The evidence does not support consistent superiority of either family across protocols and objectives.
- **Robustness.** Clean-data ranking transferred to absolute RMSE at the highest Gaussian noise setting, but reversed under five-channel imputation and severe history reduction. Relative RMSE and NASA degradation can give opposing assessments.
- **Efficiency.** In the earlier validation timing protocol, training took 63.03 s for CPU Random Forest, 6.68 s for GPU XGBoost, 4.18 s for the selected GPU LSTM, and 4.17 s for GPU GRU. Median CPU inference was approximately 0.00569, 0.00494, 0.01407, and 0.02354 ms per sample, respectively. Recurrent checkpoints were smaller at 0.086 MiB and 0.065 MiB, compared with 3.037 MiB for Random Forest and 1.787 MiB for XGBoost. Different training devices and serialization formats limit direct speed and storage comparisons.
- **Scope.** The study uses one simulation subset and validation split, with two learning rates per recurrent architecture. Bootstrapping does not capture training-seed variation or generalization to another fleet. Five noise and missing-channel realizations provide limited coverage of fault patterns. Gaussian noise, regime-mean imputation, and repeated padding may differ from operational sensor failures.
