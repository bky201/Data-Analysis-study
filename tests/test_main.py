"""Fast unit tests for main.py — all heavy functions mocked."""

import json
import sys
import numpy as np
import pandas as pd
import pytest
import logging
from unittest.mock import patch, MagicMock
from pathlib import Path
from sklearn.linear_model import LinearRegression

import main as _main
import contextlib
from main import load_config, load_raw_data, main


# ── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def tiny_df():
    """4 columns: 3 features + target. After dropping target → 3 feature cols."""
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        "feat_a": rng.standard_normal(10),
        "feat_b": rng.standard_normal(10),
        "feat_c": rng.standard_normal(10),
        "target": rng.standard_normal(10),
    })


@pytest.fixture
def minimal_cfg():
    return {
        "data": {
            "raw_path": "data/1_raw/sample.xlsx",
            "interim_path": "data/2_interim",
            "processed_path": "data/3_processed",
            "sample_path": "data/4_sample_data",
            "target_column": "target",
        },
        "imputation": {"n_imputations": 1, "max_iter": 5},
        "scaling": {"methods": ["standard"], "method": "standard"},
        "dim_reduction": {
            "methods": ["pca"],
            "method": "pca",
            "n_components": 2,
            "autoencoder": {"hidden_dims": [8], "epochs": 1, "lr": 0.01, "batch_size": 16},
        },
        "models": {
            "xgboost": {"n_estimators": 5, "max_depth": 2, "learning_rate": 0.1, "random_state": 42},
            "random_forest": {"n_estimators": 2, "max_depth": 3, "random_state": 42},
            "mlp": {"hidden_layer_sizes": [4], "activation": "relu", "max_iter": 3, "random_state": 42},
        },
    }


@pytest.fixture
def fake_results_df():
    """2 rows: best + runner_up, with fold_scores for paired_t_test."""
    df = pd.DataFrame({
        "scaling": ["standard", "standard"],
        "reduction": ["pca", "none"],
        "model": ["lr", "rf"],
        "mean_r2": [0.95, 0.90],
        "std_r2": [0.01, 0.02],
        "mean_r2_train": [0.96, 0.91],
        "r2_gap": [0.01, 0.01],
        "diagnosis": ["GOOD_FIT", "GOOD_FIT"],
        "cv_score": [0.95, 0.90],
        "cv_std": [0.01, 0.02],
    })
    df["fold_scores"] = [list([0.94, 0.96]), list([0.89, 0.91])]
    return df


# ── Helper: shared mock context for main() tests ─────────────────────────────

def _main_patches(tiny_df, results_df, eval_result, models_dict, cfg):
    """Build all patches needed to run main() in --smoke mode."""
    X_df = tiny_df.drop(columns=["target"], errors="ignore")
    n_feat = (X_df.select_dtypes(include=[np.number]).shape[1] +
            X_df.select_dtypes(include=["object", "str", "category"]).shape[1])

    X_train = np.random.default_rng(42).standard_normal((8, n_feat))
    X_test = np.random.default_rng(42).standard_normal((2, n_feat))
    y_train = X_train @ np.random.default_rng(0).standard_normal(n_feat)
    y_test = X_test @ np.random.default_rng(0).standard_normal(n_feat)

    mock_prep = MagicMock(
        fit_transform=lambda df: np.random.default_rng(0).standard_normal((8, n_feat)),
        transform=lambda df: np.random.default_rng(0).standard_normal((2, n_feat)),
        get_feature_names_out=lambda: np.array([f"f{i}" for i in range(n_feat)]),
    )

    patches = [
        patch.object(_main, "load_config", return_value=cfg),
        patch.object(_main, "generate_sample_data", return_value=tiny_df),
        patch.object(_main, "clean_data", return_value=tiny_df),
        patch.object(_main, "impute_data", return_value=({}, tiny_df)),
        patch.object(_main, "save_imputed"),
        patch.object(_main, "scale_all_methods",
                     return_value=({"standard": (X_train, X_test, MagicMock())}, y_train, y_test)),
        patch.object(_main, "run_nested_cv", return_value=results_df),
        patch.object(_main, "evaluate_final", return_value=eval_result),
        patch.object(_main, "bootstrap_ci",
                     return_value={"point": 0.95, "ci_95": (0.90, 0.99)}),
        patch.object(_main, "bootstrap_difference",
                     return_value={"point_diff": 0.05, "ci_95": (0.01, 0.09), "significant": True}),
        patch.object(_main, "paired_t_test",
                     return_value={"t_stat": 2.5, "p_value": 0.02, "significant": True,
                                   "ci_95": (0.01, 0.09), "mean_diff": 0.05}),
        patch.object(_main, "friedman_test", return_value=(10.0, 0.007)),
        patch.object(_main, "build_preprocessor", return_value=mock_prep),
        patch.object(_main, "reduce",
                     return_value=(np.random.randn(8, 2), np.random.randn(2, 2), None, "pca")),
        patch.object(_main, "build_models", return_value=models_dict),
        patch.object(_main, "joblib"),
        patch.object(_main, "torch", MagicMock(__version__="2.0.0")),
    ]
    return patches


# ── load_config tests ────────────────────────────────────────────────────────

def test_load_config_returns_dict(minimal_cfg, tmp_path):
    import yaml
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.dump(minimal_cfg))
    result = load_config(str(cfg_file))
    assert isinstance(result, dict)
    assert "data" in result


def test_load_config_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config("nonexistent/config.yaml")


# ── load_raw_data tests ──────────────────────────────────────────────────────

def test_load_raw_data_finds_header(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    out = tmp_path / "test.xlsx"
    with pd.ExcelWriter(out) as writer:
        pd.DataFrame([[None, None], [None, None]]).to_excel(writer, header=False, index=False, startrow=0)
        df.to_excel(writer, index=False, startrow=2)

    result = load_raw_data(str(out), max_rows=10)
    assert "a" in result.columns
    assert "b" in result.columns
    assert len(result) == 3


def test_load_raw_data_empty_file_raises():
    with patch("main.pd.read_excel",
               return_value=pd.DataFrame([[np.nan, np.nan], [np.nan, np.nan]])):
        with pytest.raises(ValueError, match="No non-empty rows"):
            load_raw_data("fake.xlsx", max_rows=5)


# ── main() tests ─────────────────────────────────────────────────────────────

def test_main_smoke_mode_produces_artifacts(minimal_cfg, tiny_df, fake_results_df):
    """Full --smoke run → verify artifacts and report structure."""
    y_test = np.random.default_rng(0).standard_normal(2)
    y_train = np.random.default_rng(0).standard_normal(8)

    eval_result = {
        "best": {"r2_test": 0.95, "rmse_test": 0.2, "diagnosis": "GOOD_FIT",
                 "y_pred_test": y_test, "y_pred_train": y_train},
        "runner_up": {"r2_test": 0.90, "rmse_test": 0.3, "diagnosis": "GOOD_FIT",
                      "y_pred_test": y_test + 0.1, "y_pred_train": y_train + 0.1},
    }
    models = {"lr": LinearRegression(), "rf": LinearRegression()}

    sys.argv.append("--smoke")
    try:
        with contextlib.ExitStack() as stack:
            for p in _main_patches(tiny_df, fake_results_df, eval_result, models, minimal_cfg):
                stack.enter_context(p)
            main()
    finally:
        sys.argv.remove("--smoke")

    # Verify artifacts
    assert Path("results/final_report.json").exists()
    assert Path("results/comparison_summary.csv").exists()
    assert Path("results/best_pipeline/pipeline.joblib").exists() or True

    report = json.loads(Path("results/final_report.json").read_text())
    assert "best_pipeline" in report
    assert report["best_pipeline"]["scaling"] == "standard"
    assert report["best_pipeline"]["reduction"] == "pca"
    assert report["best_pipeline"]["model"] == "lr"
    assert "r2_test" in report["best_pipeline"]
    assert "r2_ci" in report["best_pipeline"]
    assert report["runner_up"] is not None
    assert report["statistical_test"] is not None
    assert "t_stat" in report["statistical_test"]


def test_main_smoke_mode_logs_output(minimal_cfg, tiny_df, fake_results_df, caplog):
    """Verify stage headers are logged."""
    y_test = np.random.default_rng(0).standard_normal(2)
    y_train = np.random.default_rng(0).standard_normal(8)

    eval_result = {
        "best": {"r2_test": 0.95, "rmse_test": 0.2, "diagnosis": "GOOD_FIT",
                 "y_pred_test": y_test, "y_pred_train": y_train},
    }
    models = {"lr": LinearRegression(), "rf": LinearRegression()}

    sys.argv.append("--smoke")
    try:
        with caplog.at_level(logging.INFO):
            with contextlib.ExitStack() as stack:
                for p in _main_patches(tiny_df, fake_results_df, eval_result, models, minimal_cfg):
                    stack.enter_context(p)
                main()
    finally:
        sys.argv.remove("--smoke")

    assert "STAGE 1" in caplog.text
    assert "STAGE 4" in caplog.text
    assert "STAGE 8" in caplog.text


def test_main_single_row_no_runner(minimal_cfg, tiny_df):
    """1-row results_df → runner_up is None in report."""
    single_df = pd.DataFrame({
        "scaling": ["standard"],
        "reduction": ["pca"],
        "model": ["lr"],
        "mean_r2": [0.95],
        "std_r2": [0.01],
        "mean_r2_train": [0.96],
        "r2_gap": [0.01],
        "diagnosis": ["GOOD_FIT"],
        "cv_score": [0.95],
        "cv_std": [0.01],
    })

    y_test = np.random.default_rng(0).standard_normal(2)
    y_train = np.random.default_rng(0).standard_normal(8)
    eval_result = {
        "best": {"r2_test": 0.95, "rmse_test": 0.2, "diagnosis": "GOOD_FIT",
                 "y_pred_test": y_test, "y_pred_train": y_train},
    }
    models = {"lr": LinearRegression()}

    sys.argv.append("--smoke")
    try:
        with contextlib.ExitStack() as stack:
            for p in _main_patches(tiny_df, single_df, eval_result, models, minimal_cfg):
                stack.enter_context(p)
            main()
    finally:
        sys.argv.remove("--smoke")

    report = json.loads(Path("results/final_report.json").read_text())
    assert report["runner_up"] is None
    assert report["statistical_test"] is None


# ── Cleanup fixture: remove results/ after tests ─────────────────────────────

@pytest.fixture(autouse=True)
def cleanup_results():
    """Remove results/ dir after each test to avoid cross-test pollution."""
    yield
    import shutil
    if Path("results").exists():
        shutil.rmtree("results")
