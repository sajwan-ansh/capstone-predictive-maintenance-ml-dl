# Application guide

Use the sidebar to choose the dataset, page, and focused model. Prediction, scenario, and explanation pages share the selected dataset, machinery, and observation anchor for the current session. **Reset to defaults** clears the session selections and uploaded observations.

| Page | Workflow |
|---|---|
| Overview | Read the research scope and open the prediction workflow. |
| Predict & Monitor | Replay or upload an asset history. Select an anchor, inspect an input trace, compare all four estimates, and download the comparison or focused prediction. |
| Scenario Lab | Change normalized noise, seed, missing inputs, or retained observations. Download the paired clean and scenario predictions. Review archived curves and the Set 1 acquisition-axis experiment when IMS is selected. |
| Explainable AI | Use XGBoost for local TreeSHAP. Select another family for local mean-imputation sensitivity. Review archived shift, omission, and agreement views. |
| Model Performance | Change the benchmark and metric. Inspect error tails, uncertainty or seed variation, and recorded efficiency. Download the selected archived comparison. |
| Cross-Dataset Research | Compare ranks and relative effects under the documented protocols. Download the source comparison table. |
| Methodology and Limitations | Review the target definitions, validation design, and proper interpretation of results. |

## CSV uploads

Choose **CSV upload** under **Input source**. The sample CSV reflects the selected dataset and, for IMS, the selected outer fold. Use the exact column names from that sample. Files must contain finite numeric measurements, identifiers, and observation anchors in the declared schema. Uploaded measurements are in their original units. The app applies the frozen normalization.

- **FD004** uses `engine_id`, `cycle`, `setting_1` through `setting_3`, and the 17 selected `sensor_*` columns. Each engine needs unique, consecutive positive integer cycles. A history shorter than 30 is left-padded by repeating its earliest available observation.
- **IMS** uses `bearing`, a timezone-free ISO `timestamp`, and the selected fold's feature columns. A clean prediction needs seven consecutive snapshots from the same bearing with positive gaps no greater than 15 minutes. The upload accepts extracted vibration features at bearing level. Raw waveform upload is outside the implemented interface because its app-level extraction parity was not established.

Reference RUL and failure labels are excluded from the upload schema. Benchmark replay adds reference labels to the output after model inference.

## Verification and interpretation

The archived FD004 CUDA recurrent predictions and both CPU tree predictors are checked with an absolute tolerance of 1e-8 cycles. The CPU recurrent fallback is checked with backend-specific bounds of 0.05 cycles for LSTM and 0.001 cycles for GRU. Those bounds cover independently observed maxima of 0.0425568 and 0.00042725 cycles on the official fixtures. IMS uses its research verifier's relative tolerance of 1e-7 and absolute tolerance of 1e-6 hours.

Prediction latency measures the warm model call and its prediction postprocessing. Archived efficiency uses the workloads described in the research. IMS estimates calendar hours to its documented acquisition endpoint, a proxy with uncertain relation to physical failure. Negative held-out IMS R² is visible on the benchmark page. The dashboard is a research prototype for replay and uploads.
