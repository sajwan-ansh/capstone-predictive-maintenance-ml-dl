# Predictive Maintenance Analytics

**Robust and Explainable Remaining Useful Life Prediction**

A local Streamlit research dashboard for NASA C-MAPSS FD004 and IMS Bearing. It runs the frozen Random Forest, XGBoost, LSTM and GRU models using historical replay or uploaded observations.

## Launch on Windows

From this application directory, run the following in PowerShell. Set the path to the original project that contains both datasets, the experiments, and the existing Python environment.

```powershell
.\launch.ps1 -ResearchRoot 'C:\path\to\original\research-project'
```

Open http://127.0.0.1:8501. The launch script uses the research project's `.venv_fd004_dl\Scripts\python.exe` by default. Use `-Python` for an equivalent existing interpreter, `-Port` for another local port, or `-Headless` to suppress automatic browser opening. The tested environment is Python 3.13.5 with Streamlit 1.45.1, Plotly 5.24.1 and PyTorch 2.8.0+cu126.

The app expects the original `CMAPSSData`, `processed_FD004`, `processed_IMS`, `experiments_FD004` and `experiments_IMS` directories. It verifies frozen manifest hashes and checks required files at startup. Application settings also accept the `PMA_RESEARCH_ROOT` environment variable for direct Streamlit launches.

## Streamlit Community Cloud

Deploy this repository's `main` branch with `app/app.py` as the entry point and Python 3.13. The app locates the checked-out research artifacts automatically. The bundled FD004 replay file contains the selected sensors and operating settings from the 248 public NASA test trajectories, and the terminal fixture is included for verification. Local replay prefers the original files when present.

`app/requirements.txt` specifies CPU-only inference packages for Linux hosting. The app displays the active inference device. FD004 recurrent CPU estimates can differ slightly from the archived CUDA values. The verification report records measured deviations from the original benchmark when running on the local test environment.

## Verify

```powershell
$env:PMA_RESEARCH_ROOT = 'C:\path\to\original\research-project'
$env:PYTHONPATH = '.'
& (Join-Path $env:PMA_RESEARCH_ROOT '.venv_fd004_dl\Scripts\python.exe') -B tests/test_application.py
```

This regenerates `APPLICATION_VERIFICATION.json` in the app directory. Exact archived FD004 recurrent parity uses CUDA. The measured CPU differences and explicit fallback bounds are documented in the app guide. The source directory is accessed read-only.

See [Application guide](APPLICATION_GUIDE.md) for the pages and input schemas, and [Faculty demo guide](FACULTY_DEMO_GUIDE.md) for the two reproducible demonstrations. `requirements-app.txt` documents the app packages. Use the existing environment for frozen-model compatibility.
