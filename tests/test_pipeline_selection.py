"""Fast unit tests for run_nested_cv — no real ML training."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from sklearn.linear_model import LinearRegression

import src.pipeline_selection as _ps
from src.pipeline_selection import run_nested_cv

# ── Local fixtures (complement conftest.py, don't override it) ───────────────

@pytest.fixture
def tiny_data():
    """20 rows × 3 features — runs in <1 ms."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((20, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + rng.standard_normal(20) * 0.1
    return X, y


@pytest.fixture
def num_cols():
    return ["f0", "f1", "f2"]


@pytest.fixture
def cat_cols():
    return []


@pytest.fixture
def minimal_cfg():
    return {
        "scaling": {"methods": ["robust"], "method": "robust"},
        "dim_reduction": {
            "methods": ["none"],
            "method": "none",
            "n_components": 2,
            "autoencoder": {"hidden_dims": [8]},
        },
        "models": {},
    }


# ── Helper: patch the 4 functions at the import site ─────────────────────────

def _patches(models=None):
    mock_prep = MagicMock()
    mock_prep.return_value = MagicMock(
        fit_transform=lambda df: df.values,
        transform=lambda df: df.values,
    )
    p1 = patch.object(_ps, "build_preprocessor", mock_prep)
    p2 = patch.object(_ps, "reduce",
                      side_effect=lambda X_tr, X_val, cfg: (X_tr, X_val, None, None))
    p3 = patch.object(_ps, "build_models",
                      return_value=models or {"lr": LinearRegression()})
    p4 = patch.object(_ps, "diagnose_overfitting", return_value="ok")
    return p1, p2, p3, p4


# ── Tests ────────────────────────────────────────────────────────────────────

def test_returns_dataframe(tiny_data, num_cols, cat_cols, minimal_cfg):
    X, y = tiny_data
    p1, p2, p3, p4 = _patches()
    with p1, p2, p3, p4:
        from src.pipeline_selection import run_nested_cv
        result = run_nested_cv(X, y, num_cols, cat_cols, minimal_cfg,
                               n_splits=2, n_repeats=1)

    assert isinstance(result, pd.DataFrame)
    expected = {"scaling", "reduction", "model", "mean_r2",
                "std_r2", "mean_r2_train", "r2_gap", "diagnosis",
                "cv_score", "cv_std", "fold_scores"}
    assert expected.issubset(result.columns)


def test_sorted_descending(tiny_data, num_cols, cat_cols, minimal_cfg):
    X, y = tiny_data
    p1, p2, p3, p4 = _patches()
    with p1, p2, p3, p4:
        from src.pipeline_selection import run_nested_cv
        result = run_nested_cv(X, y, num_cols, cat_cols, minimal_cfg,
                               n_splits=2, n_repeats=1)

    vals = result["mean_r2"].tolist()
    assert vals == sorted(vals, reverse=True)


def test_row_count(tiny_data, num_cols, cat_cols):
    X, y = tiny_data
    cfg = {
        "scaling": {"methods": ["robust", "standard"], "method": "robust"},
        "dim_reduction": {
            "methods": ["none", "pca"],
            "method": "none",
            "n_components": 2,
            "autoencoder": {"hidden_dims": [8]},
        },
        "models": {},
    }
    p1, p2, p3, p4 = _patches(models={"lr": LinearRegression(), "rf": LinearRegression()})
    with p1, p2, p3, p4:
        result = run_nested_cv(X, y, num_cols, cat_cols, cfg,
                               n_splits=2, n_repeats=1)

    assert len(result) == 8


def test_fold_scores_length(tiny_data, num_cols, cat_cols, minimal_cfg):
    X, y = tiny_data
    p1, p2, p3, p4 = _patches()
    with p1, p2, p3, p4:
        from src.pipeline_selection import run_nested_cv
        result = run_nested_cv(X, y, num_cols, cat_cols, minimal_cfg,
                               n_splits=3, n_repeats=2)

    assert len(result.iloc[0]["fold_scores"]) == 6


def test_reduce_failure_skips_pair(tiny_data, num_cols, cat_cols):
    X, y = tiny_data
    cfg = {
        "scaling": {"methods": ["robust"], "method": "robust"},
        "dim_reduction": {
            "methods": ["pca", "autoencoder"],
            "method": "none",
            "n_components": 2,
            "autoencoder": {"hidden_dims": [8]},
        },
        "models": {},
    }

    def reduce_side_effect(X_tr, X_val, cfg_local):
        if cfg_local["dim_reduction"]["method"] == "autoencoder":
            raise RuntimeError("AE failed")
        return X_tr, X_val, None, None

    p1, _, p3, p4 = _patches()
    with p1, \
         patch("src.pipeline_selection.reduce", side_effect=reduce_side_effect), \
         p3, p4:
        from src.pipeline_selection import run_nested_cv
        result = run_nested_cv(X, y, num_cols, cat_cols, cfg,
                               n_splits=2, n_repeats=1)

    assert "pca" in result["reduction"].values
    assert "autoencoder" not in result["reduction"].values


def test_r2_gap_math(tiny_data, num_cols, cat_cols, minimal_cfg):
    X, y = tiny_data
    p1, p2, p3, p4 = _patches()
    with p1, p2, p3, p4:
        from src.pipeline_selection import run_nested_cv
        result = run_nested_cv(X, y, num_cols, cat_cols, minimal_cfg,
                               n_splits=2, n_repeats=1)

    row = result.iloc[0]
    assert abs(row["r2_gap"] - (row["mean_r2_train"] - row["mean_r2"])) < 1e-9
