"""Fast unit tests for statistical_test.py — tiny arrays, low n_boot."""

import numpy as np
import pytest
from sklearn.metrics import r2_score

from src.statistical_test import (
    bootstrap_ci,
    bootstrap_difference,
    paired_t_test,
    friedman_test,
)


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def perfect_fit():
    """y_pred == y_true → R² = 1."""
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    return y, y.copy()


@pytest.fixture
def good_fit():
    """Near-perfect linear fit with small noise."""
    rng = np.random.default_rng(42)
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    y_pred = y + rng.standard_normal(10) * 0.1
    return y, y_pred


@pytest.fixture
def bad_fit():
    """Constant prediction → poor R²."""
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    y_pred = np.full(10, 5.5)
    return y, y_pred


# ── bootstrap_ci ─────────────────────────────────────────────────────────────

def test_bootstrap_ci_perfect_fit(perfect_fit):
    y, y_pred = perfect_fit
    result = bootstrap_ci(y, y_pred, n_boot=50, seed=42)

    assert result["point"] == pytest.approx(1.0)
    assert result["ci_95"][0] == pytest.approx(1.0)
    assert result["ci_95"][1] == pytest.approx(1.0)


def test_bootstrap_ci_good_fit(good_fit):
    y, y_pred = good_fit
    result = bootstrap_ci(y, y_pred, n_boot=100, seed=42)

    assert result["point"] > 0.9
    assert result["ci_95"][0] > 0.7
    assert result["ci_95"][1] <= 1.0
    assert result["ci_95"][0] < result["ci_95"][1]


def test_bootstrap_ci_bad_fit(bad_fit):
    y, y_pred = bad_fit
    result = bootstrap_ci(y, y_pred, n_boot=50, seed=42)

    assert result["point"] < 0.5
    assert result["ci_95"][0] < result["ci_95"][1]


def test_bootstrap_ci_deterministic_with_seed(good_fit):
    y, y_pred = good_fit
    r1 = bootstrap_ci(y, y_pred, n_boot=100, seed=123)
    r2 = bootstrap_ci(y, y_pred, n_boot=100, seed=123)
    assert r1["point"] == r2["point"]
    assert r1["ci_95"] == r2["ci_95"]


def test_bootstrap_ci_different_seeds_differ(good_fit):
    y, y_pred = good_fit
    r1 = bootstrap_ci(y, y_pred, n_boot=100, seed=1)
    r2 = bootstrap_ci(y, y_pred, n_boot=100, seed=2)
    assert r1["ci_95"] != r2["ci_95"]


# ── bootstrap_difference ─────────────────────────────────────────────────────

def test_bootstrap_difference_identical_models(good_fit):
    """Same model twice → diff ≈ 0, not significant."""
    y, y_pred = good_fit
    result = bootstrap_difference(y, y_pred, y_pred.copy(), n_boot=50, seed=42)

    assert result["point_diff"] == pytest.approx(0.0, abs=1e-10)
    assert result["significant"] is False


def test_bootstrap_difference_different_models():
    """Model A is much better than B → significant positive diff."""
    rng = np.random.default_rng(42)
    y = np.arange(1.0, 21.0)
    y_pred_a = y + rng.standard_normal(20) * 0.1
    y_pred_b = np.full(20, 10.5)

    result = bootstrap_difference(y, y_pred_a, y_pred_b, n_boot=100, seed=42)

    assert result["point_diff"] > 0.5
    assert result["significant"] is True
    assert result["ci_95"][0] > 0


def test_bootstrap_difference_returns_correct_keys(good_fit):
    y, y_pred = good_fit
    result = bootstrap_difference(y, y_pred, y_pred.copy(), n_boot=50, seed=42)
    assert set(result.keys()) == {"point_diff", "ci_95", "significant"}


# ── paired_t_test ────────────────────────────────────────────────────────────

def test_paired_t_test_identical_scores():
    scores = [0.8, 0.85, 0.9, 0.82, 0.88]
    result = paired_t_test(scores, scores[:])

    assert np.isnan(result["t_stat"])
    assert result["mean_diff"] == pytest.approx(0.0)


def test_paired_t_test_significant_difference():
    """Model A consistently better → significant."""
    scores_a = [0.90, 0.92, 0.88, 0.91, 0.89]
    scores_b = [0.70, 0.72, 0.68, 0.71, 0.69]
    result = paired_t_test(scores_a, scores_b)

    assert result["mean_diff"] > 0.15
    assert result["p_value"] < 0.05
    assert result["significant"] == True
    assert result["ci_95"][0] > 0


def test_paired_t_test_not_significant():
    """Small difference → not significant."""
    scores_a = [0.80, 0.82, 0.79, 0.81, 0.80]
    scores_b = [0.79, 0.81, 0.80, 0.80, 0.79]
    result = paired_t_test(scores_a, scores_b)

    assert result["significant"] == False
    assert result["p_value"] >= 0.05


def test_paired_t_test_returns_correct_keys():
    scores_a = [0.9, 0.85, 0.92]
    scores_b = [0.88, 0.84, 0.90]
    result = paired_t_test(scores_a, scores_b)
    expected = {"mean_diff", "ci_95", "t_stat", "p_value", "significant"}
    assert expected.issubset(result.keys())


def test_paired_t_test_ci_contains_mean():
    """The mean_diff should always be inside the CI."""
    scores_a = [0.90, 0.85, 0.88, 0.92, 0.87]
    scores_b = [0.80, 0.78, 0.82, 0.85, 0.81]
    result = paired_t_test(scores_a, scores_b)

    ci_lo, ci_hi = result["ci_95"]
    assert ci_lo <= result["mean_diff"] <= ci_hi


# ── friedman_test ────────────────────────────────────────────────────────────

def test_friedman_test_identical_models():
    """All models have same scores → chi2 is nan (tie correction 0/0)."""
    scores = [0.8, 0.85, 0.9, 0.82, 0.88]
    fold_scores = {"model_a": scores, "model_b": scores[:], "model_c": scores[:]}
    chi2, p = friedman_test(fold_scores)

    assert np.isnan(chi2) or chi2 == pytest.approx(0.0, abs=1e-10)


def test_friedman_test_significant():
    """Clearly different models → significant."""
    fold_scores = {
        "good": [0.95, 0.93, 0.96, 0.94, 0.92],
        "bad":  [0.50, 0.48, 0.52, 0.51, 0.49],
        "mid":  [0.75, 0.73, 0.76, 0.74, 0.72],
    }
    chi2, p = friedman_test(fold_scores)

    assert chi2 > 5.0
    assert p < 0.05


def test_friedman_test_returns_tuple():
    fold_scores = {
        "a": [0.8, 0.9, 0.85],
        "b": [0.7, 0.8, 0.75],
        "c": [0.6, 0.7, 0.65],
    }
    result = friedman_test(fold_scores)
    assert isinstance(result, tuple)
    assert len(result) == 2
    chi2, p = result
    assert 0 <= p <= 1
