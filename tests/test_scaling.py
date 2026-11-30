"""Tests for scaling module (build_preprocessor, scale_all_methods, save_processed)."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.scaling import build_preprocessor, scale_all_methods, save_processed


def _make_config(methods=None, method="standard") -> dict:
    """Build a minimal config for scaling tests."""
    if methods is None:
        methods = ["standard", "minmax", "robust"]
    return {
        "scaling": {
            "method": method,
            "methods": methods,
        },
        "evaluation": {
            "test_size": 0.2,
            "random_state": 42,
        },
    }


def _make_df(n=50, n_num=3, n_cat=2, target="Target") -> pd.DataFrame:
    """Small DataFrame with numeric, categorical, and target columns."""
    rng = np.random.default_rng(42)
    data = {}
    for i in range(n_num):
        data[f"num_{i}"] = rng.standard_normal(n)
    for i in range(n_cat):
        data[f"cat_{i}"] = rng.choice(["A", "B", "C"], size=n)
    data[target] = rng.integers(0, 2, size=n)
    return pd.DataFrame(data)


class TestBuildPreprocessor(unittest.TestCase):

    def test_standard_scaler(self):
        cfg = _make_config(method="standard")
        pre = build_preprocessor(cfg, ["a", "b"], ["c"])
        X = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [10.0, 20.0, 30.0, 40.0, 50.0],
            "c": ["X", "Y", "X", "Y", "X"],
        })
        result = np.asarray(pre.fit_transform(X), dtype=np.float64)
        self.assertAlmostEqual(result[:, 0].mean(), 0.0, places=5)
        self.assertAlmostEqual(result[:, 1].mean(), 0.0, places=5)

    def test_minmax_scaler(self):
        cfg = _make_config(method="minmax")
        pre = build_preprocessor(cfg, ["a", "b"], [])
        X = pd.DataFrame({"a": [1.0, 5.0, 10.0], "b": [2.0, 8.0, 20.0]})
        result = np.asarray(pre.fit_transform(X), dtype=np.float64)
        self.assertGreaterEqual(result.min(), 0.0)
        self.assertLessEqual(result.max(), 1.0)

    def test_robust_scaler(self):
        cfg = _make_config(method="robust")
        pre = build_preprocessor(cfg, ["a", "b"], [])
        X = pd.DataFrame({"a": [1.0, 5.0, 10.0], "b": [2.0, 8.0, 20.0]})
        result = np.asarray(pre.fit_transform(X), dtype=np.float64)
        self.assertAlmostEqual(np.median(result[:, 0]), 0.0, places=5)
        self.assertAlmostEqual(np.median(result[:, 1]), 0.0, places=5)

    def test_unknown_method_raises(self):
        cfg = _make_config(method="bogus")
        with self.assertRaises(ValueError) as ctx:
            build_preprocessor(cfg, ["a"], [])
        self.assertIn("bogus", str(ctx.exception))


class TestScaleAllMethods(unittest.TestCase):

    def _run(self, df, cfg, target="Target"):
        with tempfile.TemporaryDirectory() as tmpdir:
            results, y_train, y_test = scale_all_methods(df, cfg, target, tmpdir)
            return results, y_train, y_test, Path(tmpdir)

    def test_returns_all_methods(self):
        df = _make_df()
        cfg = _make_config(methods=["standard", "minmax"])
        results, _, _, _ = self._run(df, cfg)
        self.assertEqual(set(results.keys()), {"standard", "minmax"})

    def test_output_shapes(self):
        df = _make_df(n=50)
        cfg = _make_config(methods=["standard"])
        results, _, _, _ = self._run(df, cfg)
        X_train_s, X_test_s, _ = results["standard"]
        self.assertEqual(X_train_s.shape[0], 40)
        self.assertEqual(X_test_s.shape[0], 10)
        self.assertEqual(X_train_s.shape[1], 5)
        self.assertEqual(X_test_s.shape[1], 5)

    def test_files_created(self):
        df = _make_df(n=50)
        cfg = _make_config(methods=["standard", "minmax"])
        with tempfile.TemporaryDirectory() as tmpdir:
            scale_all_methods(df, cfg, "Target", tmpdir)
            p = Path(tmpdir)
            self.assertTrue((p / "y.npy").exists())
            self.assertTrue((p / "X_train_standard.npy").exists())
            self.assertTrue((p / "X_test_standard.npy").exists())
            self.assertTrue((p / "X_train_minmax.npy").exists())
            self.assertTrue((p / "X_test_minmax.npy").exists())


class TestSaveProcessed(unittest.TestCase):

    def test_creates_files(self):
        X_train = np.random.randn(10, 5)
        X_test = np.random.randn(5, 5)
        y = np.array([0, 1, 0, 1, 0])
        with tempfile.TemporaryDirectory() as tmpdir:
            save_processed(X_train, X_test, y, tmpdir)
            self.assertTrue(Path(tmpdir, "X_train.npy").exists())
            self.assertTrue(Path(tmpdir, "X_test.npy").exists())
            self.assertTrue(Path(tmpdir, "y.npy").exists())

    def test_y_none_skips_y_file(self):
        X_train = np.random.randn(10, 5)
        X_test = np.random.randn(5, 5)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_processed(X_train, X_test, None, tmpdir)
            self.assertTrue(Path(tmpdir, "X_train.npy").exists())
            self.assertFalse(Path(tmpdir, "y.npy").exists())

    def test_saved_content_matches(self):
        X_train = np.random.randn(10, 5)
        X_test = np.random.randn(5, 5)
        y = np.array([0, 1, 0, 1, 0, 0, 1, 0, 1, 0])
        with tempfile.TemporaryDirectory() as tmpdir:
            save_processed(X_train, X_test, y, tmpdir)
            np.testing.assert_array_equal(
                np.load(Path(tmpdir, "X_train.npy")), X_train
            )
            np.testing.assert_array_equal(
                np.load(Path(tmpdir, "y.npy")), y
            )


if __name__ == "__main__":
    unittest.main()
