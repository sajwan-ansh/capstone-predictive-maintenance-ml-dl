# FD004 preprocessing artifacts

Tracked artifacts include the fitted scaler and K-means object, regime normalization tables, window metadata, selected sensors, flattened feature names, and preprocessing configuration. The eight generated NumPy arrays are excluded from Git.

Acquire the data per [data/README.md](../data/README.md) and run [the preprocessing notebook](../01_CMAPSS_EDA.ipynb) from the repository root through Step 16 to generate `arrays/X_*.npy` and `arrays/y_*.npy`. Expected partition sizes are 49,294 fitting, 11,955 validation, 41,214 full test, and 248 terminal test windows, each with shape 30 × 17. Use a second checkout if the tracked artifact snapshots must remain byte-identical while regenerating arrays.
