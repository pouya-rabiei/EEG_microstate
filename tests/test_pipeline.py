"""Small selection and labeling examples. No study data required."""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Scripts"))
from labels import ORDERS, RUN1_ORDERS
from clustering import select_k_by_gev_elbow


class PipelineTests(unittest.TestCase):
    def test_forward_gain(self):
        frame = pd.DataFrame({"k": [6, 3, 5, 4], "GEV": [.81, .70, .79, .75]})
        selected, _ = select_k_by_gev_elbow(frame)
        self.assertEqual(selected, 5)

    def test_exact_threshold(self):
        frame = pd.DataFrame({"k": [3, 4], "GEV": [.8, .84]})
        self.assertEqual(select_k_by_gev_elbow(frame)[0], 4)

    def test_manual_orders(self):
        self.assertEqual(len(ORDERS), 5)
        for order in ORDERS:
            self.assertEqual(sorted(order), list(range(5)))
        for k, order in RUN1_ORDERS.items():
            self.assertEqual(sorted(order), list(range(k)))
