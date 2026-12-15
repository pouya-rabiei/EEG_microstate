"""Data-free checks for map matching, permutation output and paired IDs."""
from importlib import import_module
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests

from clustering import gain_to_next, match, select_k
from config import FOLDERS, METRICS, STATES

temporal = import_module("Scripts.16_temporal_statistics")
transitions = import_module("Scripts.14_transition_statistics")


class PipelineTests(unittest.TestCase):
    def test_first_small_gain_to_next_k(self):
        gev = pd.Series([.5, .6, .625, .65], index=range(3, 7))
        self.assertEqual(select_k(gev.iloc[::-1]), 4)
        self.assertAlmostEqual(gain_to_next(gev).loc[4], .025 / .6)
        self.assertTrue(np.isnan(gain_to_next(gev).loc[6]))
        self.assertEqual(select_k(pd.Series([.7, .72, .73], index=[3, 4, 5])), 3)

    def test_strict_cutoff_and_fallback(self):
        self.assertEqual(select_k(pd.Series([.80, .84, .85], index=[3, 4, 5])), 4)
        self.assertEqual(select_k(pd.Series([.50, .60, .70], index=[3, 4, 5])), 5)
        with self.assertRaises(ValueError):
            select_k(pd.Series([.50, .51], index=[3, 5]))

    def test_matching(self):
        maps = np.random.default_rng(0).normal(size=(3, 20))
        order, r = match(maps, -maps[[2, 0, 1]])
        np.testing.assert_array_equal(order, [1, 2, 0])
        np.testing.assert_allclose(r, -1)

    def test_paired_transitions(self):
        x = np.arange(3 * 36).reshape(3, 6, 6)
        a, b, matched = transitions.align_cap_pair(x, list("abc"), x[::-1], list("cba"))
        np.testing.assert_array_equal(a, b)
        self.assertEqual(len(matched), 3)

    def test_permutations(self):
        rng = np.random.default_rng(25)
        rows = []
        for group in FOLDERS:
            for subject in range(10 + int(group == "Cap-MC")):
                for state in STATES:
                    rows.append(dict(Group=group, subject=f"sub-{subject}", Microstate=state,
                                     Template="pooled_k6", **dict(zip(METRICS, rng.random(4)))))
        frame = pd.DataFrame(rows)
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"MICROSTATE_N_PERM": "1000"}):
            root = Path(folder)
            path = root / "input.csv"
            frame.to_csv(path, index=False)
            with patch.object(temporal, "TEMPORAL", path), patch.object(temporal, "comparison_dir", root):
                temporal.main()
            for name, size in [("omnibus", 4), ("posthoc", 24)]:
                table = pd.read_csv(root / f"NHST_temporal_{name}.csv")
                self.assertEqual(len(table), 4 * size)
                for _, family in table.groupby("Comparison"):
                    self.assertEqual(len(family), size)
                    self.assertTrue(family.p_perm.between(1 / 1001 - 1e-12, 1).all())
                    np.testing.assert_allclose(family.p_corrected,
                                               multipletests(family.p_perm, method="fdr_bh")[1])
            a = frame[frame.Microstate.eq("A")].pivot(index="subject", columns="Group",
                                                       values=METRICS[0]).dropna()
            self.assertAlmostEqual(table.iloc[0].t_value, ttest_rel(a.Cap, a["Cap-MC"]).statistic)
            self.assertEqual(table.iloc[0].n_paired, 10)
