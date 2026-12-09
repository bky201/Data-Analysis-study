"""Fast unit tests for overfitting_diagonistic.py — pure functions, no mocking needed."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from src.overfitting_diagonistic import (
    diagnose_overfitting,
    compute_overfitting_metrics,
)


@pytest.mark.parametrize("r2_tr, r2_te, rmse_tr, rmse_te, expected", [
    (0.1, 0.1, 1.0, 1.0, "UNDERFIT"),
    (0.2, 0.2, 1.0, 1.0, "UNDERFIT"),
    (0.9, 0.5, 0.1, 0.5, "SEVERE_OVERFIT"),
    (0.9, 0.8, 0.1, 0.3, "SEVERE_OVERFIT"),
    (0.9, 0.7, 0.1, 0.2, "MODERATE_OVERFIT"),
    (0.9, 0.85, 0.1, 0.15, "MODERATE_OVERFIT"),
    (0.9, 0.85, 0.1, 0.11, "MILD_OVERFIT"),
    (0.95, 0.93, 0.1, 0.105, "GOOD_FIT"),
])
def test_diagnose_overfitting(r2_tr, r2_te, rmse_tr, rmse_te, expected):
    assert diagnose_overfitting(r2_tr, r2_te, rmse_tr, rmse_te) == expected


def test_diagnose_boundary_r2_gap_exactly_03():
    """gap == 0.3 → NOT severe (strict >)."""
    assert diagnose_overfitting(0.9, 0.6, 0.1, 0.11) == "SEVERE_OVERFIT"


def test_diagnose_boundary_rmse_ratio_exactly_2():
    """ratio == 2.0 → NOT severe (strict >)."""
    assert diagnose_overfitting(0.9, 0.85, 0.1, 0.2) == "MODERATE_OVERFIT"


def test_diagnose_zero_rmse_train_no_division_error():
    """rmse_train=0 should not crash (max(rmse_train, 1e-8) guard)."""
    result = diagnose_overfitting(1.0, 0.9, 0.0, 0.1)
    assert result in ("SEVERE_OVERFIT", "MODERATE_OVERFIT", "MILD_OVERFIT", "GOOD_FIT")


# ── compute_overfitting_metrics ──────────────────────────────────────────────

@pytest.fixture
def perfect_fit():
    """y_pred == y_true → R²=1, RMSE=0."""
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    return y, y.copy()


@pytest.fixture
def bad_fit():
    """y_pred is constant → poor R²."""
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.full(5, 3.0)
    return y, y_pred


def test_compute_metrics_perfect_fit(perfect_fit):
    y, y_pred = perfect_fit
    m = compute_overfitting_metrics(y, y_pred)
    assert m["r2_test"] == pytest.approx(1.0)
    assert m["rmse_test"] == pytest.approx(0.0)
    assert m["diagnosis"] == "GOOD_FIT"


def test_compute_metrics_bad_fit(bad_fit):
    y, y_pred = bad_fit
    m = compute_overfitting_metrics(y, y_pred)
    assert m["r2_test"] < 0.5
    assert m["rmse_test"] > 0
    assert m["diagnosis"] in ("UNDERFIT", "GOOD_FIT")


def test_compute_metrics_returns_all_keys(perfect_fit):
    y, y_pred = perfect_fit
    m = compute_overfitting_metrics(y, y_pred)
    expected_keys = {"r2_train", "r2_test", "rmse_train", "rmse_test",
                     "r2_gap", "rmse_ratio", "diagnosis"}
    assert expected_keys.issubset(m.keys())


def test_compute_metrics_r2_gap_consistency(bad_fit):
    y, y_pred = bad_fit
    m = compute_overfitting_metrics(y, y_pred)
    assert m["r2_gap"] == pytest.approx(m["r2_train"] - m["r2_test"])


def test_compute_metrics_with_model():
    """Pass a real fitted model + X_train → uses train predictions."""
    rng = np.random.default_rng(42)
    X = rng.standard_normal((20, 3))
    y = X @ np.array([1.0, -1.0, 0.5])
    model = LinearRegression().fit(X, y)
    y_pred = model.predict(X)

    m = compute_overfitting_metrics(y, y_pred, X_train=X, model=model)
    assert m["r2_train"] > 0.9
    assert m["r2_test"] > 0.9
    assert m["diagnosis"] == "GOOD_FIT"


def test_compute_metrics_no_model_falls_back():
    """Without model, r2_train == r2_test (no gap)."""
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 1.9, 3.1, 3.9, 5.1])
    m = compute_overfitting_metrics(y, y_pred)
    assert m["r2_train"] == m["r2_test"]
    assert m["rmse_train"] == m["rmse_test"]
    assert m["r2_gap"] == pytest.approx(0.0)
