"""Tests for clean_data in cleaning module."""

import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

from src.cleaning import clean_data


class TestCleanData:
    """Unit tests for the clean_data function."""

    def _make_config(self, **overrides) -> dict:
        """Build a default config, allowing per-test overrides."""
        config = {
            "cleaning": {
                "drop_columns": [],
                "min_unique_threshold": 2,
                "max_missing_ratio": 0.5,
            }
        }
        for key, val in overrides.items():
            config["cleaning"][key] = val
        return config

    def _run(self, raw_df: pd.DataFrame, config: dict) -> pd.DataFrame:
        """Helper: run clean_data, return result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = Path(tmpdir)
            out_path = Path(tmpdir)
            result = clean_data(raw_df, raw_path, out_path, config)
            return result

    # ── Numeric coercion ────────────────────────────────────────────

    def test_numeric_coercion_mean_fill(self):
        """Object column with >80% numeric gets coerced to float64,
        non-numeric entries filled with the column mean."""
        raw = pd.DataFrame({
            "Sales": ["10", "20", "30", "40", "50", "60", "70", "80", "90", "abc"],
            "Other": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        })
        config = self._make_config()
        result = self._run(raw, config)

        assert "Sales" in result.columns
        assert result["Sales"].dtype == np.float64
        # Mean of 10..90 = 50
        assert result["Sales"].iloc[9] == pytest.approx(50.0)

    def test_numeric_coercion_skipped_below_threshold(self):
        """Column with <80% convertible values is NOT coerced."""
        raw = pd.DataFrame({
            "Mixed": ["a", "b", "c", "1", "2"],  # only 40% numeric
        })
        config = self._make_config()
        result = self._run(raw, config)

        assert not pd.api.types.is_numeric_dtype(result["Mixed"])

    def test_datetime_column_not_coerced_to_numeric(self):
        """MonthYear column is skipped during numeric coercion."""
        raw = pd.DataFrame({
            "MonthYear": ["2024-01", "2024-02", "2024-03"],
        })
        config = self._make_config()
        result = self._run(raw, config)

        assert "MonthYear" in result.columns
        assert pd.api.types.is_datetime64_any_dtype(result["MonthYear"])

    # ── Datetime conversion ────────────────────────────────────────

    def test_datetime_conversion(self):
        """MonthYear is converted to datetime."""
        raw = pd.DataFrame({
            "MonthYear": ["2024-01-15", "2024-02-15"],
            "Val": [1, 2],
        })
        config = self._make_config()
        result = self._run(raw, config)

        assert pd.api.types.is_datetime64_any_dtype(result["MonthYear"])

    # ── Column renaming ────────────────────────────────────────────

    def test_column_renaming(self):
        """Known column names are renamed correctly."""
        raw = pd.DataFrame({
            "Time index": [1, 2],
            "Dept_ID": [10, 20],
            "Dept. Name": ["A", "B"],
            "Sales units": [5, 6],
            "Area (m2)": [100, 200],
            "Opening hours": [8, 9],
        })
        config = self._make_config()
        result = self._run(raw, config)

        for new_name in ["TimeIndex", "DeptID", "DeptName", "SalesUnits", "Area(m2)", "OpeningHours"]:
            assert new_name in result.columns

    # ── Drop columns from config ───────────────────────────────────

    def test_drop_columns_from_config(self):
        """Columns listed in config['drop_columns'] are removed."""
        raw = pd.DataFrame({
            "Keep": [1, 2, 3],
            "DropMe": ["a", "b", "c"],
            "Customer": [10, 20, 30],
        })
        config = self._make_config(drop_columns=["DropMe"])
        result = self._run(raw, config)

        assert "DropMe" not in result.columns
        assert "Customer" not in result.columns  # always dropped
        assert "Keep" in result.columns

    def test_drop_nonexistent_column_safe(self):
        """Listing a column that doesn't exist doesn't raise."""
        raw = pd.DataFrame({"A": [1, 2, 3]})
        config = self._make_config(drop_columns=["Ghost"])
        result = self._run(raw, config)
        assert "A" in result.columns

    # ── Drop low-unique columns ────────────────────────────────────

    def test_drop_low_unique_columns(self):
        """Columns with nunique < threshold are dropped."""
        raw = pd.DataFrame({
            "Constant": [1, 1, 1],       # nunique=1 < 2
            "Varied":   [1, 2, 3],       # nunique=3 >= 2
        })
        config = self._make_config(min_unique_threshold=2)
        result = self._run(raw, config)

        assert "Constant" not in result.columns
        assert "Varied" in result.columns

    # ── Drop high-missing columns ──────────────────────────────────

    def test_drop_high_missing_columns(self):
        """Columns with missing ratio > max_missing_ratio are dropped."""
        raw = pd.DataFrame({
            "MostlyNull": [np.nan, np.nan, np.nan, 1.0],  # 75% missing
            "Complete":   [1.0, 2.0, 3.0, 4.0],
        })
        config = self._make_config(max_missing_ratio=0.5)
        result = self._run(raw, config)

        assert "MostlyNull" not in result.columns
        assert "Complete" in result.columns

    # ── Drop duplicates ────────────────────────────────────────────

    def test_drop_duplicates(self):
        """Duplicate rows are removed."""
        raw = pd.DataFrame({
            "A": [1, 1, 2],
            "B": [3, 3, 4],
        })
        config = self._make_config()
        result = self._run(raw, config)

        assert len(result) == 2

    # ── Output file ────────────────────────────────────────────────

    def test_output_file_created(self, sample_df):
        """interim_cleaned.csv is written to out_path."""
        config = self._make_config()

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir)
            with patch("src.cleaning.pd.read_excel") as mock_read:
                mock_read.return_value = sample_df.copy()
                clean_data(sample_df, Path("dummy.xlsx"), out_path, config)

            expected = out_path / "interim_cleaned.csv"
            assert expected.exists()
            saved = pd.read_csv(expected)
            assert len(saved) == len(sample_df)

    # ── Edge cases ─────────────────────────────────────────────────

    def test_empty_dataframe(self):
        """Empty input doesn't crash."""
        raw = pd.DataFrame()
        config = self._make_config()
        result = self._run(raw, config)
        assert len(result) == 0

    def test_all_columns_dropped(self):
        """If all columns get dropped, result is empty."""
        raw = pd.DataFrame({
            "Customer": [1, 2, 3],  # always dropped
        })
        config = self._make_config()
        result = self._run(raw, config)
        assert len(result.columns) == 0
