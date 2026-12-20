# Faculty demonstration guide

Open the app and use the two **Guided faculty demonstrations** buttons in the sidebar. Demonstrations start at the terminal observation so the same workflow can be repeated. The choices are stable identifiers from the published cohorts.

## A. NASA C-MAPSS FD004

1. Click **FD004 turbofan**. The app selects **engine 1**, its final test cycle, and the four official frozen models. Read the four live predictions and their errors against reference RUL.
2. Select a normalized model input's corresponding observed sensor, such as `sensor_11`, in the history chart. Explain the coverage and prediction anchor.
3. Open **Scenario Lab**, omit `sensor_11`, and retain **five** cycles. The comparison shows the change for each family on the same altered tensor. Reset the controls to no omission and full history to recover the clean predictions.
4. Open **Explainable AI** and keep **XGBoost** as the model focus. Review the signed grouped contributions and the additivity statement for the raw margin.
5. Open **Model Performance** and show the 248-engine official result. Use the extreme-error panel to discuss why one example and a fleet benchmark answer different questions.

## B. IMS Bearing

1. Click **IMS bearing**. The app selects **Set 2, Bearing 1**, with its corresponding held-out fold and seed **42**. Report the four estimates in calendar hours and explain the documented acquisition endpoint.
2. Inspect the bearing feature trend, such as RMS, and note the seven-snapshot clean history. Select an earlier timestamp if you want to compare a reference value above zero.
3. Open **Scenario Lab**. Set normalized Gaussian SD to **0.30**, seed **42**, and omit a selected extracted feature. Compare the clean and perturbed estimates. The separate archived Set 1 axis panel illustrates a different intervention using a surviving recorded channel.
4. Open **Explainable AI**. Compare XGBoost TreeSHAP with GRU's local imputation sensitivity by changing the model focus.
5. Open **Model Performance**. Compare the individual Set 2 results with pooled and experiment-balanced summaries, and point out negative held-out R². Discuss the three-run scope and the Set 3 archive extension on **Methodology and Limitations**.
