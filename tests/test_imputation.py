"""Tests for imputation module (impute_data, save_imputed)."""

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

# ── Mock the module-level yaml read BEFORE importing ──────────────
with patch("yaml.safe_load", return_value={}):
    from src.imputation import impute_data, save_imputed


class TestImputeData:
    """Unit tests for the impute_data function."""

    N_SAMPLES = 3
    MAX_ITER = 5

    def _make_df(self) -> pd.DataFrame:
        """Small DataFrame with categorical + numeric cols and some NaNs."""
        return pd.DataFrame({
            "Category": ["A", "B", "A", None, "B", "A", None, "B"],
            "Region":   ["X", "Y", "X", "Y", None, "X", "Y", None],
            "Value":    [10.0, None, 30.0, 40.0, 50.0, None, 70.0, 80.0],
            "Score":    [1.0, 2.0, None, 4.0, 5.0, 6.0, 7.0, None],
        })

    def _run(self, df: pd.DataFrame, n_samples: int = N_SAMPLES, max_iter: int = MAX_ITER):
        """Helper: run impute_data in a temp dir, return (all_imputed, pooled)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            impute_path = Path(tmpdir)
            all_imputed, pooled = impute_data(df, n_samples, max_iter, impute_path)
            return all_imputed, pooled, impute_path

    # ── Basic structure ────────────────────────────────────────────

    def test_returns_correct_number_of_samples(self):
        """impute_data returns exactly n_samples DataFrames."""
        df = self._make_df()
        all_imputed, pooled, _ = self._run(df, n_samples=3)
        assert len(all_imputed) == 3
        for d in all_imputed:
            assert isinstance(d, pd.DataFrame)

    def test_pooled_shape_matches_input(self):
        """Pooled result has same shape as input."""
        df = self._make_df()
        all_imputed, pooled, _ = self._run(df)
        assert pooled.shape == df.shape

    # ── No NaNs remain ─────────────────────────────────────────────

    def test_no_nans_in_pooled(self):
        """Pooled DataFrame contains no missing values."""
        df = self._make_df()
        all_imputed, pooled, _ = self._run(df)
        assert not pooled.isnull().any().any()

    def test_no_nans_in_individual_samples(self):
        """Each imputed sample contains no missing values."""
        df = self._make_df()
        all_imputed, _, _ = self._run(df)
        for i, d in enumerate(all_imputed):
            assert not d.isnull().any().any(), f"NaN in sample {i}"

    # ── Categorical values are valid ───────────────────────────────

    def test_categorical_values_are_valid(self):
        """Pooled categorical columns only contain values from the original set."""
        df = self._make_df()
        all_imputed, pooled, _ = self._run(df)

        valid_cat = {"A", "B"}
        valid_reg = {"X", "Y"}
        assert set(pooled["Category"].dropna().unique()).issubset(valid_cat)
        assert set(pooled["Region"].dropna().unique()).issubset(valid_reg)

    # ── Numeric pooling uses mean ──────────────────────────────────

    def test_numeric_pooled_is_mean_of_samples(self):
        """Pooled numeric column equals the mean across all samples."""
        df = self._make_df()
        all_imputed, pooled, _ = self._run(df, n_samples=3)

        for col in ["Value", "Score"]:
            expected = np.mean([d[col].values for d in all_imputed], axis=0)
            np.testing.assert_allclose(pooled[col].to_numpy(), expected, rtol=1e-5)

    # ── Output files ───────────────────────────────────────────────

    def test_interim_files_created(self):
        """interim_encoded.csv and interim_imputed.csv are written."""
        df = self._make_df()
        with tempfile.TemporaryDirectory() as tmpdir:
            impute_path = Path(tmpdir)
            impute_data(df, 2, 3, impute_path)

            assert (impute_path / "interim_encoded.csv").exists()
            assert (impute_path / "interim_imputed.csv").exists()

    # ── Edge cases ─────────────────────────────────────────────────

    def test_no_nans_in_input(self):
        """Works correctly when input has no missing values."""
        df = pd.DataFrame({
            "Cat": ["A", "B", "A"],
            "Num": [1.0, 2.0, 3.0],
        })
        all_imputed, pooled, _ = self._run(df, n_samples=2)
        assert len(all_imputed) == 2
        assert not pooled.isnull().any().any()

    def test_numeric_only(self):
        """Works with no categorical columns."""
        df = pd.DataFrame({
            "A": [1.0, None, 3.0, 4.0],
            "B": [None, 2.0, 3.0, None],
        })
        all_imputed, pooled, _ = self._run(df, n_samples=2)
        assert len(all_imputed) == 2
        assert not pooled.isnull().any().any()

    def test_categorical_only(self):
        """Works with no numeric columns."""
        df = pd.DataFrame({
            "Cat": ["A", None, "B", "A"],
            "Reg": [None, "X", "Y", None],
        })
        all_imputed, pooled, _ = self._run(df, n_samples=2)
        assert len(all_imputed) == 2
        assert not pooled.isnull().any().any()


class TestSaveImputed:
    """Unit tests for the save_imputed function."""

    def test_creates_one_file_per_sample(self):
        """save_imputed writes one CSV per DataFrame in the list."""
        dfs = [
            pd.DataFrame({"A": [1, 2]}),
            pd.DataFrame({"A": [3, 4]}),
            pd.DataFrame({"A": [5, 6]}),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            save_imputed(dfs, tmpdir)
            for i in range(3):
                assert Path(tmpdir, f"imputed_{i}.csv").exists()

    def test_saved_content_matches_input(self):
        """Saved CSV content matches the original DataFrame."""
        df = pd.DataFrame({"X": [10.0, 20.0], "Y": ["a", "b"]})
        with tempfile.TemporaryDirectory() as tmpdir:
            save_imputed([df], tmpdir)
            loaded = pd.read_csv(Path(tmpdir, "imputed_0.csv"))
            pd.testing.assert_frame_equal(loaded, df)
