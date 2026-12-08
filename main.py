"""
main.py — End-to-end orchestration.

Pipeline: Clean → Impute → Scale → Select (Nested CV) → Evaluate → Statistics
"""

import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras

import sys
import yaml
import json
import logging
from pathlib import Path

import pandas as pd
import numpy as np

from src.cleaning import clean_data
from src.imputation import impute_data, save_imputed
from src.scaling import scale_all_methods, build_preprocessor
from src.dim_reduction import reduce, AutoencoderTransformer, Autoencoder
from sklearn.base import clone
from src.pipeline_selection import run_nested_cv
from src.evaluation import evaluate_final
from src.statistical_test import (
    bootstrap_ci, bootstrap_difference,
    paired_t_test, friedman_test,
)

from src.sample_data import generate_sample_data
from typing import cast
from sklearn.base import BaseEstimator
from sklearn.pipeline import Pipeline
from src.models import build_models
import joblib, torch

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def load_config(path: str = "config/config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))

def load_raw_data(raw_dir: str, max_rows=50) -> pd.DataFrame:
    """
    Finds the header row automatically and loads the Excel file,
    dropping empty rows and columns.
    """
    file_path = Path(raw_dir)
    preview = pd.read_excel(file_path, header=None, nrows=max_rows)

    non_empty_mask = ~preview.isna().all(axis=1)

    if not non_empty_mask.any():
        raise ValueError("No non-empty rows found in the preview.")

    header_row_index = preview[non_empty_mask].index[0]

    df = pd.read_excel(file_path, header=header_row_index, index_col=None)
    return df


def main():

    """
    Adding a --smoke flag
    Speed in CI
    --smoke flag reduces data size and method count
    """
    cfg = load_config()

    if "--smoke" in sys.argv:
        cfg["imputation"]["n_imputations"] = 1
        cfg["dim_reduction"]["autoencoder"]["epochs"] = 10
        cfg["scaling"]["methods"] = ["standard"]
        cfg["dim_reduction"]["methods"] = ["pca"]

        raw_df = generate_sample_data(cfg["data"]["sample_path"], 100, 42)

    else:
        raw_df = load_raw_data(cfg["data"]["raw_path"])

    target_col = cfg["data"]["target_column"]
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("STAGE 1: Data Cleaning")
    logger.info("=" * 60)
    df = clean_data(
        raw_df,
        Path(cfg["data"]["raw_path"]),
        Path(cfg["data"]["interim_path"]),
        config=cfg,
    )

    logger.info("=" * 60)
    logger.info("STAGE 2: Multiple Imputation")
    logger.info("=" * 60)
    all_imputed, pooled = impute_data(
        df,
        n_samples=cfg["imputation"]["n_imputations"],
        max_iter=cfg["imputation"]["max_iter"],
        impute_path=Path(cfg["data"]["interim_path"])
    )
    save_imputed(all_imputed, cfg["data"]["interim_path"])
    df = pooled

    logger.info("=" * 60)
    logger.info("STAGE 3: Scaling")
    logger.info("=" * 60)
    all_scaled, y_train, y_test = scale_all_methods(
        df, cfg, target_col, cfg["data"]["processed_path"]
    )
    X_train_base, X_test_base, _ = all_scaled[cfg["scaling"]["methods"][0]]

    X_df = df.drop(columns=[target_col], errors="ignore")
    num_cols = X_df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X_df.select_dtypes(include=["object", "str", "category"]).columns.tolist()

    logger.info("=" * 60)
    logger.info("STAGE 4: Automated Pipeline Selection (Nested CV)")
    logger.info("=" * 60)
    results_df = run_nested_cv(
        X_train_base, y_train, num_cols, cat_cols, cfg,
        n_splits=5, n_repeats=3,
    )

    results_df.to_csv(
        results_dir / "comparison_summary.csv", index=False
    )

    logger.info("=" * 60)
    logger.info("STAGE 5: Final Evaluation (Held-Out Test)")
    logger.info("=" * 60)
    final = evaluate_final(
        X_train_base, X_test_base, y_train, y_test,
        num_cols, cat_cols, cfg, results_df,
    )

    best = final["best"]
    runner = final.get("runner_up")

    logger.info(f"\n  BEST:      R²={best['r2_test']:.4f}  RMSE={best['rmse_test']:.4f}  "
                f"[{best['diagnosis']}]")
    if runner:
        logger.info(f"  RUNNER-UP: R²={runner['r2_test']:.4f}  RMSE={runner['rmse_test']:.4f}  "
                    f"[{runner['diagnosis']}]")

    logger.info("=" * 60)
    logger.info("STAGE 6: Statistical Comparison")
    logger.info("=" * 60)

    ci_best = bootstrap_ci(y_test, best["y_pred_test"])
    logger.info(f"\n  Best R² = {ci_best['point']:.4f}  "
                f"95% CI [{ci_best['ci_95'][0]:.4f}, {ci_best['ci_95'][1]:.4f}]")

    if runner:
        diff = bootstrap_difference(y_test, best["y_pred_test"], runner["y_pred_test"])
        logger.info(f"  ΔR² (best − runner) = {diff['point_diff']:.4f}  "
                    f"95% CI [{diff['ci_95'][0]:.4f}, {diff['ci_95'][1]:.4f}]")
        logger.info(f"  Significant: {diff['significant']}")

    if "fold_scores" in results_df.columns:
        best_folds = results_df.iloc[0]["fold_scores"]
        runner_folds = results_df.iloc[1]["fold_scores"]
        if len(best_folds) == len(runner_folds):
            pt = paired_t_test(best_folds, runner_folds)
            logger.info(f"\n  Paired t-test: t={pt['t_stat']:.3f}, p={pt['p_value']:.4f}")
            logger.info(f"  Mean ΔR² = {pt['mean_diff']:.4f}  "
                        f"95% CI [{pt['ci_95'][0]:.4f}, {pt['ci_95'][1]:.4f}]")

    fold_scores_by_model = {}
    for model_name in results_df["model"].unique():
        subset = results_df[results_df["model"] == model_name]
        fold_scores_by_model[model_name] = subset["mean_r2"].tolist()

    if len(fold_scores_by_model) > 2:
        chi2, p_val = friedman_test(fold_scores_by_model)
        logger.info(f"\n  Friedman test: χ²={chi2:.3f}, p={p_val:.4f}")
        logger.info(f"  Models significantly different: {p_val < 0.05}")

    logger.info("=" * 60)
    logger.info("STAGE 7: Saving Results")
    logger.info("=" * 60)

    report = {
        "best_pipeline": {
            "scaling": results_df.iloc[0]["scaling"],
            "reduction": results_df.iloc[0]["reduction"],
            "model": results_df.iloc[0]["model"],
            "r2_test": best["r2_test"],
            "rmse_test": best["rmse_test"],
            "r2_ci": list(ci_best["ci_95"]),
            "diagnosis": best["diagnosis"],
        },
        "runner_up": None,
        "statistical_test": None,
    }

    if runner:
        report["runner_up"] = {
            "scaling": results_df.iloc[1]["scaling"],
            "reduction": results_df.iloc[1]["reduction"],
            "model": results_df.iloc[1]["model"],
            "r2_test": runner["r2_test"],
            "rmse_test": runner["rmse_test"],
            "diagnosis": runner["diagnosis"],
        }

    if "fold_scores" in results_df.columns:
        best_folds = results_df.iloc[0]["fold_scores"]
        runner_folds = results_df.iloc[1]["fold_scores"]
        if len(best_folds) == len(runner_folds):
            pt = paired_t_test(best_folds, runner_folds)
            report["statistical_test"] = {
                "t_stat": pt["t_stat"],
                "p_value": pt["p_value"],
                "significant": pt["significant"],
                "ci_95": list(pt["ci_95"]),
            }

    with open(results_dir / "final_report.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"\n[done] Final report → results/final_report.json")
    logger.info(f"[done] Comparison table → results/comparison_summary.csv")

    logger.info("=" * 60)
    logger.info("STAGE 8: Serializing Best Pipeline")
    logger.info("=" * 60)

    best_scaling   = results_df.iloc[0]["scaling"]
    best_reduction = results_df.iloc[0]["reduction"]
    best_model     = results_df.iloc[0]["model"]

    fitted_preprocessor = all_scaled[best_scaling][2]
    # print(fitted_preprocessor)

    cfg_local = {**cfg,
                "scaling": {**cfg["scaling"], "method": best_scaling},
                "dim_reduction": {**cfg["dim_reduction"], "method": best_reduction}}

    preprocessor = build_preprocessor(cfg_local, num_cols, cat_cols)
    X_train_df = pd.DataFrame(X_train_base, columns=num_cols + cat_cols)
    X_test_df  = pd.DataFrame(X_test_base, columns=num_cols + cat_cols)
    X_train_s  = np.asarray(preprocessor.fit_transform(X_train_df))
    X_test_s   = np.asarray(preprocessor.transform(X_test_df))

    X_train_r, X_test_r, _, fitted_reducer = reduce(X_train_s, X_test_s, cfg_local)

    all_models = build_models(cfg)
    fitted_model = clone(all_models[best_model])
    fitted_model.fit(X_train_r, y_train)

    steps: list[tuple[str, BaseEstimator]] = [("preprocessor", preprocessor)]
    if best_reduction != "none":
        if best_reduction == "autoencoder":
            steps.append(("reducer", AutoencoderTransformer(cast(Autoencoder, fitted_reducer))))
        else:
            steps.append(("reducer", cast(BaseEstimator, fitted_reducer)))
    steps.append(("model", fitted_model))

    full_pipeline = Pipeline(steps)

    artifact_dir = results_dir / "best_pipeline"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(full_pipeline, artifact_dir / "pipeline.joblib", compress=3)

    if best_reduction == "autoencoder":
        assert isinstance(fitted_reducer, Autoencoder)
        torch.save(fitted_reducer.state_dict(), artifact_dir / "autoencoder.pt")

    meta = {
        "scaling": best_scaling,
        "reduction": best_reduction,
        "model": best_model,
        "r2_test": best["r2_test"],
        "rmse_test": best["rmse_test"],
        "python": sys.version,
        "sklearn": __import__("sklearn").__version__,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "feature_names": preprocessor.get_feature_names_out().tolist(),
    }
    (artifact_dir / "meta.json").write_text(json.dumps(meta, indent=2))

    logger.info(f"  → {artifact_dir / 'pipeline.joblib'}")
    if best_reduction == "autoencoder":
        logger.info(f"  → {artifact_dir / 'autoencoder.pt'}")

if __name__ == "__main__":
    main()
