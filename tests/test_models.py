"""Fast unit tests for model.py — no real XGBoost, tiny sklearn models."""

import numpy as np
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

import src.models as _m
from src.models import build_models, train_and_predict


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def model_cfg():
    """Minimal config with 1-tree RF, 1-layer MLP → fits in microseconds."""
    return {
        "models": {
            "xgboost": {
                "n_estimators": 10,
                "max_depth": 2,
                "learning_rate": 0.1,
                "random_state": 42,
            },
            "random_forest": {
                "n_estimators": 2,
                "max_depth": 3,
                "random_state": 42,
            },
            "mlp": {
                "hidden_layer_sizes": [4],
                "activation": "relu",
                "max_iter": 5,
                "random_state": 42,
            },
        }
    }


@pytest.fixture
def tiny_data():
    """20 rows × 3 features — MLP early_stopping needs ≥2 in val split."""
    rng = np.random.default_rng(42)
    X_train = rng.standard_normal((20, 3))
    X_test = rng.standard_normal((5, 3))
    y_train = X_train @ np.array([1.0, -1.0, 0.5])
    y_test = X_test @ np.array([1.0, -1.0, 0.5])
    return X_train, X_test, y_train, y_test


# ── build_models tests ───────────────────────────────────────────────────────

def test_build_models_returns_dict(model_cfg):
    models = build_models(model_cfg)
    assert isinstance(models, dict)
    assert set(models.keys()) == {"xgboost", "random_forest", "mlp"}


def test_build_models_correct_types(model_cfg):
    models = build_models(model_cfg)
    assert hasattr(models["xgboost"], "fit")
    assert hasattr(models["xgboost"], "predict")
    assert isinstance(models["random_forest"], RandomForestRegressor)
    assert isinstance(models["mlp"], MLPRegressor)


def test_build_models_hyperparams(model_cfg):
    models = build_models(model_cfg)
    rf = models["random_forest"]
    assert rf.n_estimators == 2
    assert rf.max_depth == 3
    assert rf.random_state == 42

    mlp = models["mlp"]
    assert mlp.hidden_layer_sizes == (4,)
    assert mlp.activation == "relu"
    assert mlp.max_iter == 5
    assert mlp.early_stopping is True


def test_build_models_missing_key_raises():
    bad_cfg = {"models": {"xgboost": {}}}
    with pytest.raises((KeyError, TypeError)):
        build_models(bad_cfg)


# ── train_and_predict tests ──────────────────────────────────────────────────

def test_train_and_predict_returns_all_models(model_cfg, tiny_data):
    X_train, X_test, y_train, y_test = tiny_data
    models = build_models(model_cfg)
    preds = train_and_predict(models, X_train, X_test, y_train, y_test)

    assert set(preds.keys()) == {"xgboost", "random_forest", "mlp"}


def test_train_and_predict_shapes(model_cfg, tiny_data):
    X_train, X_test, y_train, y_test = tiny_data
    models = build_models(model_cfg)
    preds = train_and_predict(models, X_train, X_test, y_train, y_test)

    assert preds["random_forest"].shape == (5,)
    assert preds["mlp"].shape == (5,)
    assert preds["xgboost"] is not None


def test_train_and_predict_values_reasonable(model_cfg, tiny_data):
    """RF and MLP should produce finite numeric predictions on linear data."""
    X_train, X_test, y_train, y_test = tiny_data
    models = build_models(model_cfg)
    preds = train_and_predict(models, X_train, X_test, y_train, y_test)

    assert np.all(np.isfinite(preds["random_forest"]))
    assert np.all(np.isfinite(preds["mlp"]))
    from sklearn.metrics import r2_score
    assert r2_score(y_test, preds["random_forest"]) > 0.5
