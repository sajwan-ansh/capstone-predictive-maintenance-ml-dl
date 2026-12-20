"""Independent parity, input contracts, and Streamlit integration tests."""
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from streamlit.testing.v1 import AppTest

from maintenance.datasets.fd004 import FD004
from maintenance.datasets.ims import Bearing
from maintenance.evidence import FD_TERMINAL, table
from maintenance.explanations import tree_shap
from maintenance.inference import Predictor
from maintenance.registry import FD_SENSITIVITY, Registry, digest
from maintenance.scenarios import intervene
from maintenance.settings import CODES, FD, FOLDS, IMS, IMS_RESULTS, MODELS, SEEDS, research_root
from maintenance.ui import PAGES

OBSERVATIONS = {}


class ApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = Registry(research_root())
        cls.before = {key: digest(cls.registry.path(key)) for key in cls.registry.required}
        cls.predictor = Predictor(cls.registry)
        cls.fd = FD004(cls.registry)

    @classmethod
    def tearDownClass(cls):
        after = {key: digest(cls.registry.path(key)) for key in cls.registry.required}
        if after != cls.before:
            raise AssertionError("Research artifact hashes changed")
        OBSERVATIONS["unchanged_required_files"] = len(after)
        OBSERVATIONS["verified_frozen_hashes"] = len(cls.registry.frozen)

    def test_fd004_full_parity(self):
        root = self.registry.root
        saved = table(root, FD_TERMINAL)
        expected = np.load(root / "processed_FD004/arrays/X_test_final.npy")
        groups = dict(tuple(self.fd.examples.groupby("engine_id")))
        rebuilt = np.stack([self.fd.history(groups[row.engine_id], row.cycle).tensor()
                            for row in saved.itertuples()])
        np.testing.assert_array_equal(rebuilt, expected)
        self.assertEqual(expected.shape, (248, 30, 17))
        self.assertEqual(self.registry.fd["LSTM"]["path"], FD_SENSITIVITY)
        self.assertEqual(self.registry.fd["LSTM"]["best_epoch"], 2)
        names = self.registry.read("processed_FD004/configuration/ml_feature_names.json")
        self.assertEqual(names, [f"{f}_t-{i}" for i in range(29, -1, -1) for f in self.fd.features])
        output, _ = self.predictor.predict(FD, rebuilt)
        cpu, _ = self.predictor.predict(FD, rebuilt, MODELS[2:], device="cpu")
        parity = {}
        for model in MODELS:
            difference = float(np.max(np.abs(output[model] - saved[model].to_numpy())))
            parity[model] = difference
            if model in MODELS[:2] or torch.cuda.is_available():
                np.testing.assert_allclose(output[model], saved[model], rtol=0, atol=1e-8)
        # Explicit portability bounds based on the independently observed CPU/backend drift.
        # CUDA is used to reproduce the archived FD004 recurrent predictions.
        cpu_difference = {}
        for model, bound in (("LSTM", 0.05), ("GRU", 0.001)):
            np.testing.assert_allclose(cpu[model], saved[model], rtol=0, atol=bound)
            cpu_difference[model] = float(np.max(np.abs(cpu[model] - saved[model].to_numpy())))
        OBSERVATIONS["FD004"] = dict(windows=248, reconstruction="exact float32", runtime_max_abs_cycles=parity,
                                     cpu_recurrent_max_abs_cycles=cpu_difference, cuda=torch.cuda.is_available())

    def test_ims_full_parity(self):
        result = {}
        for fold in FOLDS:
            adapter = Bearing(self.registry, fold)
            folder = self.registry.root / f"processed_IMS/model_ready/test_{fold}/outer_refit"
            meta = pd.read_csv(folder / "test_metadata.csv", parse_dates=["timestamp"])
            with np.load(folder / "test.npz") as data:
                sequential, flat, targets = (data[name] for name in ("X_seq", "X_flat", "y_hours"))
                timestamps = data["window_timestamps"]
            groups = {asset: rows.set_index("timestamp") for asset, rows in adapter.examples.groupby("bearing")}
            restored = np.empty_like(sequential)
            for asset, positions in meta.groupby("bearing").indices.items():
                dates = pd.to_datetime(timestamps[positions].ravel(), unit="s")
                raw = groups[asset].loc[dates, list(adapter.features)].to_numpy()
                restored[positions] = ((raw - adapter.means) / adapter.scales).reshape(-1, 7, len(adapter.features))
            np.testing.assert_array_equal(restored, sequential)
            np.testing.assert_array_equal(restored.reshape(len(meta), -1), flat)
            np.testing.assert_array_equal(pd.to_datetime(timestamps[:, -1], unit="s"), meta.timestamp)
            archived = table(self.registry.root, f"{IMS_RESULTS}/{fold}_predictions.csv")
            max_error = {}
            for seed in SEEDS:
                predicted, _ = self.predictor.predict(IMS, restored, fold=fold, seed=seed)
                for family in MODELS:
                    rows = archived.loc[archived.method.eq(CODES[family]) & archived.seed.eq(seed)]
                    np.testing.assert_array_equal(rows.actual_hours, targets)
                    np.testing.assert_array_equal(rows.bearing, meta.bearing)
                    np.testing.assert_array_equal(pd.to_datetime(rows.timestamp), meta.timestamp)
                    np.testing.assert_allclose(predicted[family], rows.prediction_hours, rtol=1e-7, atol=1e-6)
                    max_error[f"{family}/{seed}"] = float(np.max(np.abs(predicted[family] - rows.prediction_hours)))
            result[fold] = dict(windows=len(meta), features=len(adapter.features),
                                reconstruction="exact float32", max_abs_hours=max_error)
        OBSERVATIONS["IMS"] = dict(checkpoints=36, model_prediction_rows=9428 * 12, folds=result)

    def test_fd004_upload_and_leakage(self):
        frame = self.fd.examples.query("engine_id == 1").head(35).copy()
        loaded = self.fd.upload(frame.to_csv(index=False).encode())
        baseline = self.fd.history(loaded, 30).tensor()
        loaded.loc[loaded.cycle.gt(30), list(self.fd.features)] = 1000
        loaded["rul"] = 9999
        np.testing.assert_array_equal(baseline, self.fd.history(loaded, 30).tensor())
        for invalid in (frame.assign(rul=99), frame.drop(columns=self.fd.features[0]),
                        frame.assign(cycle=1), frame.assign(**{self.fd.features[0]: np.nan}), frame.drop(frame.index[2])):
            with self.assertRaises(ValueError):
                self.fd.upload(invalid.to_csv(index=False).encode())

    def test_ims_upload_gap_target_and_scenarios(self):
        impl = Bearing(self.registry, "set2")
        rows = impl.examples.head(8).copy()
        uploaded = impl.upload(rows.to_csv(index=False).encode())
        anchor = uploaded.timestamp.iloc[6]
        clean = impl.history(uploaded, anchor)
        with self.assertRaisesRegex(ValueError, "seven consecutive"):
            impl.history(uploaded, uploaded.timestamp.iloc[5])
        broken = uploaded.copy()
        broken.loc[broken.index[:2], "timestamp"] -= pd.Timedelta(minutes=30)
        with self.assertRaisesRegex(ValueError, "at most 15"):
            impl.history(broken, anchor)
        with self.assertRaises(ValueError):
            impl.upload(uploaded.assign(rul_hours=1).to_csv(index=False).encode())
        with self.assertRaises(ValueError):
            Bearing(self.registry, "set1").upload(rows.to_csv(index=False).encode())
        np.testing.assert_array_equal(clean.tensor(), intervene(clean).tensor())
        modified = uploaded.assign(actual_hours=999)
        modified.loc[modified.timestamp.gt(anchor), list(impl.features)] = 999
        np.testing.assert_array_equal(clean.tensor(), impl.history(modified, anchor).tensor())
        changed = intervene(clean, noise=0.3, omitted=(impl.features[0],), retain=3, seed=45)
        np.testing.assert_array_equal(changed.tensor(), intervene(
            clean, noise=0.3, omitted=(impl.features[0],), retain=3, seed=45).tensor())
        np.testing.assert_array_equal(changed.tensor()[:5], np.repeat(changed.values[:1], 5, axis=0))
        self.assertTrue(np.all(changed.tensor()[:, 0] == 0))
        local, base, margin = tree_shap(self.predictor, IMS, changed, "set2", 42)
        self.assertEqual(len(local), 22)
        np.testing.assert_allclose(local.Contribution.sum() + base, margin, rtol=2e-5, atol=2e-4)

    def test_streamlit_pages_and_state(self):
        app = AppTest.from_file("app.py", default_timeout=75).run()
        self.assertFalse(app.exception)
        visited = []
        for page in PAGES:
            app.selectbox(key="widget_page").set_value(page).run()
            self.assertFalse(app.exception, str(app.exception))
            self.assertFalse(app.error, str(app.error))
            visited.append(page)
        next(button for button in app.button if button.label == "FD004 turbofan").click().run()
        self.assertFalse(app.error)
        self.assertEqual(app.dataframe[0].value.Unit.unique().tolist(), ["operating cycles"])
        downloads = [item.proto.label for item in app.get("download_button")]
        self.assertIn("Download prediction comparison CSV", downloads)
        self.assertIn("Download focused prediction CSV", downloads)
        app.selectbox(key="widget_page").set_value("Scenario Lab").run()
        self.assertIn("Download scenario results CSV", [item.proto.label for item in app.get("download_button")])
        app.slider(key="noise").set_value(0.3).run()
        self.assertTrue(app.dataframe[0].value["Signed change"].abs().gt(0).any())
        next(button for button in app.button if button.label == "IMS bearing").click().run()
        self.assertFalse(app.error)
        self.assertEqual(app.session_state["dataset"], IMS)
        self.assertEqual(app.session_state["fold"], "set2")
        comparison = app.dataframe[0].value
        self.assertEqual(comparison.Unit.unique().tolist(), ["calendar hours"])
        self.assertEqual(len(comparison), 4)
        for page in ("Scenario Lab", "Explainable AI", "Model Performance"):
            app.selectbox(key="widget_page").set_value(page).run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
        self.assertIn("negative R²", app.warning[0].value)
        self.assertEqual(app.session_state["fold"], "set2")
        next(button for button in app.button if button.label == "Reset to defaults").click().run()
        self.assertEqual(app.session_state["page"], "Overview")
        self.assertEqual(app.session_state["dataset"], FD)
        OBSERVATIONS["streamlit_app_test"] = {"pages": visited, "both_datasets_inference": True,
                                              "state_and_reset": True, "export_controls": True,
                                              "scenario_changes_predictions": True}


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ApplicationTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {"status": "passed" if result.wasSuccessful() else "failed", "tests": result.testsRun,
              "failures": [detail for _, detail in result.failures + result.errors], **OBSERVATIONS}
    Path("APPLICATION_VERIFICATION.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    raise SystemExit(not result.wasSuccessful())
