"""Tests for clean_data in cleaning module."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd

from src.cleaning import clean_data


class TestCleanData(unittest.TestCase):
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
        """Helper: patch read_excel, run clean_data, return result."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir)
            with patch("src.cleaning.pd.read_excel") as mock_read:
                mock_read.return_value = raw_df.copy()
                result = clean_data(Path("dummy.xlsx"), out_path, config)
            return result

    def test_numeric_coercion_mean_fill(self):
        """Object column with >80% numeric gets coerced to float64,
        non-numeric entries filled with the column mean."""
        raw = pd.DataFrame({
            "Sales": ["10", "20", "30", "40", "50", "60", "70", "80", "90", "abc"],
            "Other": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        })
        config = self._make_config()
        result = self._run(raw, config)

        self.assertIn("Sales", result.columns)
        self.assertEqual(result["Sales"].dtype, np.float64)
        self.assertAlmostEqual(result["Sales"].iloc[9], 50.0)

    def test_numeric_coercion_skipped_below_threshold(self):
        """Column with <80% convertible values is NOT coerced."""
        raw = pd.DataFrame({
            "Mixed": ["a", "b", "c", "1", "2"],
        })
        config = self._make_config()
        result = self._run(raw, config)

        self.assertFalse(pd.api.types.is_numeric_dtype(result["Mixed"]))

    def test_datetime_column_not_coerced_to_numeric(self):
        """MonthYear column is skipped during numeric coercion."""
        raw = pd.DataFrame({
            "MonthYear": ["2024-01", "2024-02", "2024-03"],
        })
        config = self._make_config()
        result = self._run(raw, config)

        self.assertIn("MonthYear", result.columns)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result["MonthYear"]))

    def test_datetime_conversion(self):
        """MonthYear is converted to datetime."""
        raw = pd.DataFrame({
            "MonthYear": ["2024-01-15", "2024-02-15"],
            "Val": [1, 2],
        })
        config = self._make_config()
        result = self._run(raw, config)

        self.assertTrue(pd.api.types.is_datetime64_any_dtype(result["MonthYear"]))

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
            self.assertIn(new_name, result.columns)

    def test_drop_columns_from_config(self):
        """Columns listed in config['drop_columns'] are removed."""
        raw = pd.DataFrame({
            "Keep": [1, 2, 3],
            "DropMe": ["a", "b", "c"],
            "Customer": [10, 20, 30],
        })
        config = self._make_config(drop_columns=["DropMe"])
        result = self._run(raw, config)

        self.assertNotIn("DropMe", result.columns)
        self.assertNotIn("Customer", result.columns)
        self.assertIn("Keep", result.columns)

    def test_drop_nonexistent_column_safe(self):
        """Listing a column that doesn't exist doesn't raise."""
        raw = pd.DataFrame({"A": [1, 2, 3]})
        config = self._make_config(drop_columns=["Ghost"])
        result = self._run(raw, config)
        self.assertIn("A", result.columns)

    def test_drop_low_unique_columns(self):
        """Columns with nunique < threshold are dropped."""
        raw = pd.DataFrame({
            "Constant": [1, 1, 1],
            "Varied":   [1, 2, 3],
        })
        config = self._make_config(min_unique_threshold=2)
        result = self._run(raw, config)

        self.assertNotIn("Constant", result.columns)
        self.assertIn("Varied", result.columns)

    def test_drop_high_missing_columns(self):
        """Columns with missing ratio > max_missing_ratio are dropped."""
        raw = pd.DataFrame({
            "MostlyNull": [np.nan, np.nan, np.nan, 1.0],
            "Complete":   [1.0, 2.0, 3.0, 4.0],
        })
        config = self._make_config(max_missing_ratio=0.5)
        result = self._run(raw, config)

        self.assertNotIn("MostlyNull", result.columns)
        self.assertIn("Complete", result.columns)

    def test_drop_duplicates(self):
        """Duplicate rows are removed."""
        raw = pd.DataFrame({
            "A": [1, 1, 2],
            "B": [3, 3, 4],
        })
        config = self._make_config()
        result = self._run(raw, config)

        self.assertEqual(len(result), 2)

if __name__ == "__main__":
    unittest.main()
