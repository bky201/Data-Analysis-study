"""Tests for scaling module (build_preprocessor, scale_all_methods, save_processed)."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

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


class TestBuildPreprocessor:

    def test_standard_scaler(self):
        cfg = _make_config(method="standard")
        pre = build_preprocessor(cfg, ["a", "b"], ["c"])
        X = pd.DataFrame({
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [10.0, 20.0, 30.0, 40.0, 50.0],
            "c": ["X", "Y", "X", "Y", "X"],
        })
        result = np.asarray(pre.fit_transform(X), dtype=np.float64)
        assert result[:, 0].mean() == pytest.approx(0.0, abs=1e-5)
        assert result[:, 1].mean() == pytest.approx(0.0, abs=1e-5)

    def test_minmax_scaler(self):
        cfg = _make_config(method="minmax")
        pre = build_preprocessor(cfg, ["a", "b"], [])
        X = pd.DataFrame({"a": [1.0, 5.0, 10.0], "b": [2.0, 8.0, 20.0]})
        result = np.asarray(pre.fit_transform(X), dtype=np.float64)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_robust_scaler(self):
        cfg = _make_config(method="robust")
        pre = build_preprocessor(cfg, ["a", "b"], [])
        X = pd.DataFrame({"a": [1.0, 5.0, 10.0], "b": [2.0, 8.0, 20.0]})
        result = np.asarray(pre.fit_transform(X), dtype=np.float64)
        assert np.median(result[:, 0]) == pytest.approx(0.0, abs=1e-5)
        assert np.median(result[:, 1]) == pytest.approx(0.0, abs=1e-5)

    def test_unknown_method_raises(self):
        cfg = _make_config(method="bogus")
        with pytest.raises(ValueError, match="bogus"):
            build_preprocessor(cfg, ["a"], [])

    def test_no_num_cols(self):
        cfg = _make_config(method="standard")
        pre = build_preprocessor(cfg, [], ["cat1"])
        names = [name for name, _, _ in pre.transformers if name != "remainder"]  # type: ignore[attr-defined]
        assert "cat" in names
        assert "num" not in names

    def test_no_cat_cols(self):
        cfg = _make_config(method="standard")
        pre = build_preprocessor(cfg, ["n1", "n2"], [])
        names = [name for name, _, _ in pre.transformers if name != "remainder"]  # type: ignore[attr-defined]
        assert "num" in names
        assert "cat" not in names

    def test_transform_output_shape(self):
        cfg = _make_config(method="standard")
        pre = build_preprocessor(cfg, ["a", "b"], ["c"])
        X = pd.DataFrame({
            "a": [1.0, 2.0, 3.0],
            "b": [4.0, 5.0, 6.0],
            "c": ["X", "Y", "X"],
        })
        result = pre.fit_transform(X)
        assert result.shape == (3, 3)


class TestScaleAllMethods:

    def _run(self, df, cfg, target="Target"):
        with tempfile.TemporaryDirectory() as tmpdir:
            results, y_train, y_test = scale_all_methods(df, cfg, target, tmpdir)
            return results, y_train, y_test, Path(tmpdir)

    def test_returns_all_methods(self):
        df = _make_df()
        cfg = _make_config(methods=["standard", "minmax"])
        results, _, _, _ = self._run(df, cfg)
        assert set(results.keys()) == {"standard", "minmax"}

    def test_output_shapes(self):
        df = _make_df(n=50)
        cfg = _make_config(methods=["standard"])
        results, _, _, _ = self._run(df, cfg)
        X_train_s, X_test_s, _ = results["standard"]
        assert X_train_s.shape[0] == 40
        assert X_test_s.shape[0] == 10
        assert X_train_s.shape[1] == 5
        assert X_test_s.shape[1] == 5

    def test_files_created(self):
        df = _make_df(n=50)
        cfg = _make_config(methods=["standard", "minmax"])
        with tempfile.TemporaryDirectory() as tmpdir:
            scale_all_methods(df, cfg, "Target", tmpdir)
            p = Path(tmpdir)
            assert (p / "y.npy").exists()
            assert (p / "X_train_standard.npy").exists()
            assert (p / "X_test_standard.npy").exists()
            assert (p / "X_train_minmax.npy").exists()
            assert (p / "X_test_minmax.npy").exists()

    def test_saved_arrays_match_results(self):
        df = _make_df(n=50)
        cfg = _make_config(methods=["standard"])
        with tempfile.TemporaryDirectory() as tmpdir:
            results, _, _ = scale_all_methods(df, cfg, "Target", tmpdir)
            saved = np.load(Path(tmpdir) / "X_train_standard.npy")
            np.testing.assert_array_equal(saved, results["standard"][0])

    def test_y_train_test_split(self):
        df = _make_df(n=50)
        cfg = _make_config(methods=["standard"])
        _, y_train, y_test, _ = self._run(df, cfg)
        assert len(y_train) + len(y_test) == 50
        assert len(y_train) == 40
        assert len(y_test) == 10

    def test_no_nans_in_output(self):
        df = _make_df(n=50)
        cfg = _make_config(methods=["standard", "minmax", "robust"])
        results, _, _, _ = self._run(df, cfg)
        for method, (Xtr, Xte, _) in results.items():
            assert not np.isnan(Xtr).any(), f"NaN in {method} train"
            assert not np.isnan(Xte).any(), f"NaN in {method} test"


class TestSaveProcessed:

    def test_creates_files(self):
        X_train = np.random.randn(10, 5)
        X_test = np.random.randn(5, 5)
        y = np.array([0, 1, 0, 1, 0])
        with tempfile.TemporaryDirectory() as tmpdir:
            save_processed(X_train, X_test, y, tmpdir)
            assert Path(tmpdir, "X_train.npy").exists()
            assert Path(tmpdir, "X_test.npy").exists()
            assert Path(tmpdir, "y.npy").exists()

    def test_y_none_skips_y_file(self):
        X_train = np.random.randn(10, 5)
        X_test = np.random.randn(5, 5)
        with tempfile.TemporaryDirectory() as tmpdir:
            save_processed(X_train, X_test, None, tmpdir)
            assert Path(tmpdir, "X_train.npy").exists()
            assert not Path(tmpdir, "y.npy").exists()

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
