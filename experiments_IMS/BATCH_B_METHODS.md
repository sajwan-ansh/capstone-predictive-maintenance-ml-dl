# IMS Bearing Batch B | Benchmark methods

## Experimental protocol

Batch B consumes the verified Batch A NPZ archives and fold-specific preprocessing parameters. The regression target remains calendar hours until the IMS readme recording endpoint, with the Batch A cutoff retained for Set 3. Each outer fold holds out a physical shaft experiment. Its development experiments trade places as fitting and validation groups in two inner directions. Fold-specific normalization and selected feature order are used as stored. Recurrent models receive the same values as the tree models, reshaped into seven steps in chronological order. Failure type, run identity, timestamps and trajectory age are excluded from the vibration models. Age is supplied only to the age baseline. The common prediction rule floors estimates at zero hours and uses no upper cap.

The three descriptive baselines fit the mean and median window targets or an empirical residual lifetime curve. For each fitting experiment, reconstruct the calendar span from the first acquisition timestamp and the fitting target. For test age, subtract the first observed acquisition timestamp from the anchor timestamp. This uses the rig clock and handles irregular intervals without converting snapshot counts to hours. Give each fitting experiment equal weight. At age a, average duration minus a among fitting experiments with duration at least a. Return zero after the largest supported fitting age. The held-out endpoint and duration are never supplied to any baseline. This estimator assumes that the start of acquisition is observable and can deteriorate sharply beyond the development age range.

## Model selection and final training

All candidate searches use seed 42 and arithmetic mean RMSE over the two inner validation experiments, with equal experiment weight. Each direction uses the same clipping rule as the benchmark. Exact score ties go to the first candidate in the declared search order. Configuration selection and outer budgets are fixed before scoring held-out experiments. Seed 42 is the primary benchmark by design. Additional fits at seeds 43 and 44 retain the selected configuration and budget. The extra seeds measure retraining variability within a fold.

Random Forest uses scikit-learn bootstrap forests on the time-major flattened vectors. The three configurations vary tree count from 48 to 80, maximum depth from 8 to unrestricted, and minimum leaf size from 2 to 6. XGBoost uses the CPU histogram algorithm and squared-error objective. Its three candidates vary depth from 3 to 5, learning rate from 0.05 to 0.10 and minimum child weight from 3 to 6. Each inner fit has a 300-round ceiling and stops after 20 rounds without improvement in clipped validation RMSE. The final round count is the mean of the two best inner round counts rounded half up, with no outer evaluation set.

LSTM and GRU use one recurrent layer, hidden size 64 and a common linear scalar head over the final hidden output. Both use Adam, batch size 128, and MSE on target values standardized with fitting-window mean and population standard deviation. Inputs and network training use float32. The two learning rates are 0.001 and 0.0003. Each inner run trains for 30 epochs, selecting the checkpoint with the lowest clipped validation RMSE. The final training budget is the arithmetic mean of the two selected epochs rounded half up. The final recurring fit uses both development experiments and retains the state at the fixed terminal epoch. Training uses GPU when the existing PyTorch CUDA runtime exposes it. Seeds drive initialization and minibatch order, and PyTorch deterministic algorithms are enforced. Tree learners fit on CPU.

The outer manifest hashes the plan, fit arrays and metadata, preprocessing configuration, baseline parameters, candidate selections, checkpoint state and model metadata for all seeds. All three manifests are verified before the outer benchmarking script loads held-out partitions. The read-only preprocessing integrity replay checks held-out data structure and target alignment as specified by Batch A.

## Performance and descriptive error analysis

RMSE, MAE, mean signed error and maximum overestimation are in hours. Bias is prediction minus actual. The overestimation percentage counts strictly positive errors. Maximum overestimation is zero if no prediction exceeds its target. R squared is evaluated on each stated partition. Pooled metrics weight each window equally. Experiment-balanced metrics average the three per-run values, including per-run RMSE and R squared. The balanced maximum overestimation column is the mean of experiment maxima. Pooled maximum overestimation is the maximum across all windows.

The asymmetric penalty is absolute error divided by the outer development median RUL, with weight two for overestimation and weight one for underestimation. This dimensionless linear penalty reflects the higher cost of deferred maintenance in this benchmark and avoids importing FD004 cycle constants. The weight represents a fixed reporting convention. Pooled penalty values combine development scales, while each per-run penalty is internally comparable across methods.

Near, middle and far stages are defined by the fitting target terciles for each outer fold. Actual held-out RUL is used only to assign evaluation rows to these reporting groups after prediction. Empty stages are omitted, and coverage is provided alongside stage metrics. Paired errors compare methods on the same experiment, timestamp and bearing. These differences, residual distributions, and extreme overestimation cases are descriptive. The three physical experiments are the independent units. Overlapping windows and the two Set 1 bearings remain dependent. No ordinary window bootstrap, significance test or narrow confidence interval is used. Seed standard deviations describe training variability and do not quantify experiment-level uncertainty.

## Computational efficiency and verification

Training wall time is measured per final model and seed, excluding serialization, tuning and artifact reloading. Recurrent timing synchronizes CUDA before recording elapsed time. CPU latency uses the first 128 held-out windows, three warm-up calls, then 15 timed calls, reporting median and 95th-percentile batch durations and median milliseconds per window. Inputs are already prepared in memory. The timed operation includes model prediction and clipping, and the age baseline computes timestamp differences. File size is the serialized checkpoint size. The baseline rows share one fold parameter file. Recurrent parameter counts vary with selected feature count. CPU inference and CPU or CUDA training times describe this workstation and runtime configuration.

Each saved outer checkpoint is reloaded independently from the scoring instance. Reproduced predictions are checked at relative tolerance 1e-7 and absolute tolerance 1e-6 hours, alongside exact target and metadata alignment. Scikit-learn and direct arithmetic independently reconstruct the saved fold, bearing, pooled and experiment-balanced metrics.

The training host reported an NVIDIA GeForce RTX 4050 Laptop GPU, 6,141 MiB total GPU memory and driver 576.02. The environment manifest records the installed PyTorch/CUDA, XGBoost, scikit-learn, NumPy and pandas versions, and the CPU topology exposed to the process.

The inner candidate table and learning histories are stored under results/inner. Archived XGBoost candidates were deterministically replayed from the identical inner inputs and verified against the original selection scores before saving. They remain separate from the frozen outer checkpoints.

## Notebook kernel and read-only verification

In VS Code, choose **Select Kernel → Python Environments**, then select the project's .venv_fd004_dl/Scripts/python.exe. This is the Anaconda-derived Python 3.13.5 environment with PyTorch 2.8.0+cu126. Anaconda base does not contain PyTorch. The notebook verification cell explicitly dispatches the verifier through the project interpreter, including when the display kernel is Anaconda base. From the project root in PowerShell, run:

```powershell
.\.venv_fd004_dl\Scripts\python.exe experiments_IMS/evaluate_ims.py --verify-only
```

The verification-only entry point hashes existing inputs and reloads the saved predictors, recomputes metrics, and prints JSON. Verification does not write the result tables or model artifacts.
