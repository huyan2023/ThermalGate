import unittest

import numpy as np
import torch

from thermal_gate.chiptherm_model import ThermalUNet
from thermal_gate.chiptherm_pipeline import rasterize, risk_score


class ChipThermTests(unittest.TestCase):
    def test_rasterization_conserves_power(self):
        row = {
            "package_width_mm": 40.0,
            "package_height_mm": 20.0,
            "layout_json": '{"chiplets":[{"name":"A","position":{"x":0,"y":0},"size":{"width":10,"height":10}}]}',
            "chiplet_power_W_json": '{"A":50.0}',
        }
        density = rasterize(row)
        cell_area = 40.0 * 20.0 / 64**2
        self.assertAlmostEqual(float(density.sum() * cell_area), 50.0, places=4)

    def test_model_output_contract(self):
        model = ThermalUNet().eval()
        density = torch.zeros(2, 1, 64, 64)
        size = torch.tensor([[40.0, 40.0], [50.0, 30.0]])
        with torch.inference_mode():
            output = model(density, size)
        self.assertEqual(tuple(output.shape), (2, 1, 64, 64))
        self.assertTrue(torch.isfinite(output).all())

    def test_risk_score_is_finite_and_label_free(self):
        mean = np.ones((4, 1, 64, 64), dtype=np.float32) * 350
        std = np.ones_like(mean) * 0.1
        ood = np.arange(4, dtype=np.float32)
        features = np.ones((4, 5), dtype=np.float32)
        score = risk_score(mean, std, ood, features)
        self.assertEqual(score.shape, (4,))
        self.assertTrue(np.isfinite(score).all())


if __name__ == "__main__":
    unittest.main()
