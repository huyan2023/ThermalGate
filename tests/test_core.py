import unittest

import numpy as np

from thermal_gate.core import (
    CachedPredictor, GateResult, RFFEnsemble, ThermalSample, calibrate_gate,
    gate_scores, make_synthetic_dataset, run_experiment, temperature_metrics,
)


class ThermalGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make_synthetic_dataset()
        cls.model = RFFEnsemble(n_features=128, ensemble_size=2).fit(cls.data["train"])

    def test_dataset_split_and_target_packages(self):
        self.assertEqual(len(self.data["train"]), 350)
        self.assertEqual(len(self.data["calibration"]), 45)
        self.assertEqual(len(self.data["test"]), 90)
        source = {s.package_id for s in self.data["train"] + self.data["calibration"]}
        target = {s.package_id for s in self.data["test"]}
        self.assertFalse(source & target)

    def test_perfect_prediction_metrics(self):
        truth = np.stack([s.truth for s in self.data["test"][:4]])
        metrics = temperature_metrics(truth, truth)
        self.assertEqual(metrics["MAE"], 0.0)
        self.assertEqual(metrics["Top50"], 0.0)

    def test_prediction_contract(self):
        pred = self.model.predict(self.data["test"][:5])
        self.assertEqual(pred.mean.shape, (5, 32, 32))
        self.assertEqual(pred.std.shape, (5, 32, 32))
        self.assertTrue(np.isfinite(pred.mean).all())
        self.assertTrue((pred.std >= 0).all())

    def test_gate_uses_no_labels(self):
        samples = self.data["test"][:10]
        pred = self.model.predict(samples)
        features = np.stack([s.features for s in samples])
        a = gate_scores(pred, features)
        b = gate_scores(pred, features)
        np.testing.assert_array_equal(a, b)
        self.assertTrue(np.isfinite(a).all())

    def test_calibration_accepts_target_fraction(self):
        result = calibrate_gate(np.arange(100), np.arange(100), 0.65)
        self.assertIsInstance(result, GateResult)
        self.assertGreaterEqual(result.accepted.mean(), 0.64)
        self.assertLessEqual(result.accepted.mean(), 0.66)

    def test_selective_simulation_loop(self):
        oracle = lambda samples: np.stack([s.truth for s in samples])
        result = run_experiment(
            self.data["test"], self.model, oracle, strategy="risk",
            budget_fraction=0.15, train_samples=self.data["train"],
            calibration_samples=self.data["calibration"],
        )
        self.assertEqual(result.budget, 14)
        self.assertEqual(len(result.queried_indices), 14)
        self.assertEqual(len(set(result.queried_indices)), 14)
        self.assertLess(result.metrics["simulation_reduction"], 1.0)
        self.assertTrue(np.isfinite(result.final_prediction).all())
        for idx in result.queried_indices:
            np.testing.assert_array_equal(result.final_prediction[idx], self.data["test"][idx].truth)

    def test_no_feedback_leaves_unqueried_prediction_unchanged(self):
        oracle = lambda samples: np.stack([s.truth for s in samples])
        result = run_experiment(
            self.data["test"][:20], self.model, oracle, strategy="random",
            budget_fraction=0.2, feedback=False,
            calibration_samples=self.data["calibration"],
        )
        untouched = np.ones(20, dtype=bool)
        untouched[result.queried_indices] = False
        np.testing.assert_array_equal(result.final_prediction[untouched], result.initial_prediction[untouched])

    def test_cached_predictor_alignment(self):
        samples = self.data["test"][:3]
        pred = self.model.predict(samples)
        cached = CachedPredictor(pred.mean, pred.std, [s.sample_id for s in samples])
        loaded = cached.predict(samples)
        np.testing.assert_allclose(loaded.mean, pred.mean, rtol=1e-6, atol=1e-5)


from thermal_gate.week2_diagnosis import hotspot_centroid
from thermal_gate.real_pipeline import (
    RealRFFEnsemble, choose_queries, expand_grid, extract_features, load_scope, pool_grid,
)


class RealPipelineTests(unittest.TestCase):
    def test_grid_pooling_and_expansion(self):
        field = np.arange(2 * 64 * 64, dtype=np.float32).reshape(2, 64, 64)
        pooled = pool_grid(field)
        self.assertEqual(pooled.shape, (2, 8, 8))
        expanded = expand_grid(pooled)
        self.assertEqual(expanded.shape, field.shape)
        self.assertEqual(float(expanded[0, 0, 0]), float(field[0, :8, :8].mean()))

    def test_feature_extraction_contract(self):
        inputs = np.zeros((3, 64, 64, 7), dtype=np.float32)
        inputs[:, :, :, 0] = 5
        inputs[:, :, :, 1] = np.linspace(0, 1, 64)[None, None, :]
        inputs[:, :, :, 2] = np.linspace(0, 1, 64)[None, :, None]
        inputs[:, :, :, 3] = 2
        inputs[:, :, :, 4] = 300
        inputs[:, :, :, 5] = 1000
        inputs[:, :, :, 6] = 0.1
        features = extract_features(inputs)
        self.assertEqual(features.shape, (3, 13))
        self.assertTrue(np.isfinite(features).all())

    def test_real_surrogate_smoke(self):
        rng = np.random.default_rng(3)
        features = rng.normal(size=(40, 13)).astype(np.float32)
        truth = rng.normal(size=(40, 64, 64)).astype(np.float32)
        model = RealRFFEnsemble(n_features=16, ensemble_size=2).fit(features, truth)
        mean, std, ood = model.predict(features[:5])
        self.assertEqual(mean.shape, (5, 64, 64))
        self.assertEqual(std.shape, (5, 64, 64))
        self.assertEqual(ood.shape, (5,))

    def test_mat_loader_dimension_contract(self):
        import tempfile
        from pathlib import Path
        import h5py
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "level4_steady"
            folder.mkdir()
            inputs = np.zeros((2, 7, 1, 64, 64), dtype=np.float32)
            outputs = np.zeros((2, 1, 64, 64), dtype=np.float32)
            with h5py.File(folder / "input.mat", "w") as handle:
                handle["data"] = inputs
            with h5py.File(folder / "output.mat", "w") as handle:
                handle["data"] = outputs
            loaded = load_scope(Path(tmp), "level4")
            self.assertEqual(loaded["features"].shape, (2, 13))
            self.assertEqual(loaded["truth"].shape, (2, 64, 64))

    def test_hotspot_centroid_tracks_peak_location(self):
        field = np.zeros((64, 64), dtype=np.float32)
        field[40:45, 50:55] = 10
        centroid = hotspot_centroid(field)
        self.assertAlmostEqual(float(centroid[0]), 42.0, places=1)
        self.assertAlmostEqual(float(centroid[1]), 52.0, places=1)

    def test_queries_are_case_balanced(self):
        cases = np.array(["a"] * 10 + ["b"] * 10)
        scores = np.arange(20)
        for strategy in ("random", "risk"):
            picked = choose_queries(scores, cases, per_case=3, strategy=strategy)
            self.assertEqual(len(picked), 6)
            self.assertEqual(float((cases[picked] == "a").mean()), 0.5)


if __name__ == "__main__":
    unittest.main()
