"""Fast unit tests for evaluate_final — no real scaling/reduction/XGBoost."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch, MagicMock
from sklearn.linear_model import LinearRegression

import src.evaluation as _ev
from src.evaluation import evaluate_final


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def tiny_data():
    """10 train / 5 test × 3 features."""
    rng = np.random.default_rng(42)
    X_train = rng.standard_normal((10, 3))
    X_test = rng.standard_normal((5, 3))
    y_train = X_train @ np.array([1.0, -1.0, 0.5])
    y_test = X_test @ np.array([1.0, -1.0, 0.5])
    return X_train, X_test, y_train, y_test


@pytest.fixture
def num_cols():
    return ["f0", "f1", "f2"]


@pytest.fixture
def cat_cols():
    return []


@pytest.fixture
def cfg():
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


@pytest.fixture
def results_df():
    """Minimal results_df with 2 rows (best + runner_up)."""
    return pd.DataFrame({
        "scaling": ["robust", "standard"],
        "reduction": ["none", "pca"],
        "model": ["lr", "lr"],
        "mean_r2": [0.95, 0.90],
    })


# ── Helper ───────────────────────────────────────────────────────────────────

def _patches(models=None):
    mock_prep = MagicMock()
    mock_prep.return_value = MagicMock(
        fit_transform=lambda df: df.values,
        transform=lambda df: df.values,
    )
    p1 = patch.object(_ev, "build_preprocessor", mock_prep)
    p2 = patch.object(_ev, "reduce",
                      side_effect=lambda X_tr, X_te, c: (X_tr, X_te, None, "none"))
    p3 = patch.object(_ev, "build_models",
                      return_value=models or {"lr": LinearRegression()})
    p4 = patch.object(_ev, "compute_overfitting_metrics",
                      side_effect=lambda y_tr, y_tr_p, y_te, y_te_p: {
                          "r2_train": float(np.corrcoef(y_tr, y_tr_p)[0, 1] ** 2),
                          "r2_test": float(np.corrcoef(y_te, y_te_p)[0, 1] ** 2),
                          "rmse_test": float(np.sqrt(np.mean((y_te - y_te_p) ** 2))),
                      })
    return p1, p2, p3, p4


# ── Tests ────────────────────────────────────────────────────────────────────

def test_returns_dict_with_best_and_runner_up(tiny_data, num_cols, cat_cols, cfg, results_df):
    X_train, X_test, y_train, y_test = tiny_data
    p1, p2, p3, p4 = _patches()
    with p1, p2, p3, p4:
        result = evaluate_final(X_train, X_test, y_train, y_test,
                                num_cols, cat_cols, cfg, results_df)

    assert isinstance(result, dict)
    assert "best" in result
    assert "runner_up" in result


def test_metrics_contain_expected_keys(tiny_data, num_cols, cat_cols, cfg, results_df):
    X_train, X_test, y_train, y_test = tiny_data
    p1, p2, p3, p4 = _patches()
    with p1, p2, p3, p4:
        result = evaluate_final(X_train, X_test, y_train, y_test,
                                num_cols, cat_cols, cfg, results_df)

    for label in ["best", "runner_up"]:
        m = result[label]
        assert "r2_train" in m
        assert "r2_test" in m
        assert "rmse_test" in m
        assert "y_pred_test" in m
        assert "y_pred_train" in m


def test_predictions_have_correct_shape(tiny_data, num_cols, cat_cols, cfg, results_df):
    X_train, X_test, y_train, y_test = tiny_data
    p1, p2, p3, p4 = _patches()
    with p1, p2, p3, p4:
        result = evaluate_final(X_train, X_test, y_train, y_test,
                                num_cols, cat_cols, cfg, results_df)

    assert result["best"]["y_pred_test"].shape == (5,)
    assert result["best"]["y_pred_train"].shape == (10,)
    assert result["runner_up"]["y_pred_test"].shape == (5,)


def test_predictions_are_finite(tiny_data, num_cols, cat_cols, cfg, results_df):
    X_train, X_test, y_train, y_test = tiny_data
    p1, p2, p3, p4 = _patches()
    with p1, p2, p3, p4:
        result = evaluate_final(X_train, X_test, y_train, y_test,
                                num_cols, cat_cols, cfg, results_df)

    assert np.all(np.isfinite(result["best"]["y_pred_test"]))
    assert np.all(np.isfinite(result["runner_up"]["y_pred_test"]))


def test_single_row_results_df(tiny_data, num_cols, cat_cols, cfg):
    """If results_df has only 1 row, only 'best' should appear."""
    X_train, X_test, y_train, y_test = tiny_data
    single_df = pd.DataFrame({
        "scaling": ["robust"],
        "reduction": ["none"],
        "model": ["lr"],
        "mean_r2": [0.95],
    })
    p1, p2, p3, p4 = _patches()
    with p1, p2, p3, p4:
        result = evaluate_final(X_train, X_test, y_train, y_test,
                                num_cols, cat_cols, cfg, single_df)

    assert "best" in result
    assert "runner_up" not in result


def test_r2_test_is_reasonable(tiny_data, num_cols, cat_cols, cfg, results_df):
    """Linear data + LinearRegression → R² should be very high."""
    X_train, X_test, y_train, y_test = tiny_data
    p1, p2, p3, p4 = _patches()
    with p1, p2, p3, p4:
        result = evaluate_final(X_train, X_test, y_train, y_test,
                                num_cols, cat_cols, cfg, results_df)

    assert result["best"]["r2_test"] > 0.9
