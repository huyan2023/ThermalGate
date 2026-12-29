import unittest

import numpy as np

from thermal_gate.advanced_experiments import (
    feedback_correct, fit_gates, gate_accept, pool_holdout, select_queries,
)


class AdvancedExperimentTests(unittest.TestCase):
    def setUp(self):
        self.cases = np.array(["a"] * 10 + ["b"] * 10)
        self.features = np.random.default_rng(0).normal(size=(20, 3)).astype(np.float32)
        self.prediction = np.zeros((20, 1, 8, 8), dtype=np.float32)
        self.scores = np.arange(20, dtype=np.float32)

    def test_pool_holdout_is_case_balanced(self):
        pool, holdout = pool_holdout(self.cases, 6)
        self.assertEqual(int(pool.sum()), 12)
        self.assertEqual(int(holdout.sum()), 8)
        for case in ["a", "b"]:
            self.assertEqual(int((pool & (self.cases == case)).sum()), 6)

    def test_all_selection_strategies_are_unique_and_balanced(self):
        for strategy in ["random", "risk", "mixed", "hotspot", "diversity"]:
            picked = select_queries(self.scores, self.features, self.prediction, self.cases, 3, strategy)
            self.assertEqual(len(picked), 6)
            self.assertEqual(len(set(picked.tolist())), 6)
            self.assertEqual(int((self.cases[picked] == "a").sum()), 3)

    def test_field_feedback_reduces_known_spatial_bias(self):
        target = self.prediction.copy()
        target[self.cases == "a"] += 2.0
        target[self.cases == "b"] -= 1.0
        pool, holdout = pool_holdout(self.cases, 6)
        query_idx = select_queries(self.scores, self.features, self.prediction, self.cases, 2, "random")
        holdout_idx = np.flatnonzero(holdout)
        corrected = feedback_correct(self.prediction, target, self.features, self.cases,
                                     query_idx, holdout_idx, "field_mean")
        before = np.abs(self.prediction[holdout_idx] - target[holdout_idx]).mean()
        after = np.abs(corrected[holdout_idx] - target[holdout_idx]).mean()
        self.assertLess(after, before)

    def test_gate_fit_and_decision_contract(self):
        rng = np.random.default_rng(1)
        cal_risk = rng.normal(size=100)
        cal_mae = cal_risk + rng.normal(scale=0.2, size=100)
        gates = fit_gates(cal_risk, cal_mae, cal_risk, np.ones(100), 0.5)
        accepted = gate_accept(gates["quantile_50"], cal_risk, cal_risk, np.ones(100))
        self.assertEqual(accepted.shape, (100,))
        self.assertAlmostEqual(float(accepted.mean()), 0.5, places=1)


if __name__ == "__main__":
    unittest.main()
