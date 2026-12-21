"""Small selection and labeling examples. No study data required."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Scripts"))
from clustering import select_k_by_gev_elbow
from config import MAP_ORDER, K


class PipelineTests(unittest.TestCase):
    def test_forward_gain(self):
        frame = pd.DataFrame({"k": [6, 3, 5, 4], "GEV": [0.81, 0.70, 0.79, 0.75]})
        selected, _ = select_k_by_gev_elbow(frame)
        self.assertEqual(selected, 5)

    def test_exact_threshold(self):
        frame = pd.DataFrame({"k": [3, 4], "GEV": [0.8, 0.84]})
        self.assertEqual(select_k_by_gev_elbow(frame)[0], 4)

    def test_manual_order(self):
        self.assertEqual(sorted(MAP_ORDER), list(range(K)))
