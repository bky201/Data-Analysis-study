# predict.py
"""Production inference: load serialized pipeline and predict on raw data."""

import json
import sys
import yaml
from pathlib import Path
from typing import Optional

import joblib
import torch
import numpy as np
import pandas as pd

from src.dim_reduction import Autoencoder, AutoencoderTransformer

def load_config(path: str = "config/config.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))

class InferencePipeline:
    def __init__(self, model_dir: str = "results/best_pipeline"):
        self.model_dir = Path(model_dir)
        self.config = load_config()

        # Artifact paths
        self.pipeline_path = self.model_dir / "pipeline.joblib"
        self.meta_path = self.model_dir / "meta.json"
        self.ae_path = self.model_dir / "autoencoder.pt"

        self._load_artifacts()

    def _load_artifacts(self):
        """Load the full pipeline + metadata, handling autoencoder deserialization."""
        if not self.pipeline_path.exists():
            raise FileNotFoundError(
                f"Missing pipeline at '{self.pipeline_path}'. Run main.py first."
            )

        print(f"📦 Loading pipeline from '{self.pipeline_path}'...")

        # Load metadata
        self.metadata = json.loads(self.meta_path.read_text())

        # Load the full sklearn Pipeline (preprocessor → reducer → model)
        self.pipeline = joblib.load(self.pipeline_path)

        # If autoencoder, reload weights from native .pt (joblib may have stale refs)
        if self.metadata["reduction"] == "autoencoder":
            if not self.ae_path.exists():
                raise FileNotFoundError(f"Missing autoencoder weights: '{self.ae_path}'")

            print(f"🤖 Loading PyTorch autoencoder weights from '{self.ae_path}'...")
            ae_step = dict(self.pipeline.steps)["reducer"]
            assert isinstance(ae_step, AutoencoderTransformer)
            ae_step.model.load_state_dict(
                torch.load(self.ae_path, map_location="cpu")
            )
            ae_step.model.eval()

        print(
            f"🎯 Loaded: {self.metadata['scaling']} ➔ "
            f"{self.metadata['reduction']} ➔ {self.metadata['model']}"
        )

    def predict(self, raw_df: pd.DataFrame) -> np.ndarray:
        """Run raw data through the full inference pipeline.

        Args:
            raw_df: Unprocessed DataFrame (may contain IDs, missing values, target column).
        Returns:
            np.ndarray of predictions.
        """
        df = raw_df.copy()

        # 1. Drop unwanted columns
        drop_cols = self.config["cleaning"]["drop_columns"]
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
        target_col = self.config["data"]["target_column"]
        if target_col in df.columns:
            df = df.drop(columns=[target_col])

        # 2. Coerce numeric-looking object columns
        DATETIME_COLUMNS = {"MonthYear"}
        for col in df.select_dtypes(include=["object", "str"]).columns:
            if col in DATETIME_COLUMNS:
                continue
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() > len(df) * 0.8:
                df[col] = converted

        # 3. Full pipeline: impute → scale → reduce → model
        predictions = self.pipeline.predict(df)
        return predictions


# ==========================================
# SIMULATED LIVE DEPLOYMENT TEST
# ==========================================
if __name__ == "__main__":
    print("--- Starting Live Inference Verification ---")

    try:
        engine = InferencePipeline(model_dir="results/best_pipeline")
    except Exception as e:
        print(f"\n❌ Initialization Error: {e}")
        print("💡 Ensure you have executed main.py first.")
        sys.exit(1)

    new_raw_payload = pd.DataFrame({
        "id": ["ID_NEW_99", "ID_NEW_100", "ID_NEW_101"],
        "unwanted_col": [0.123, 0.456, 0.789],
        "DeptName": ["Engineering", "Sales", "Marketing"],
        "City": ["Berlin", "Paris", "Madrid"],
        "Country": ["Germany", "France", "Spain"],
        "OpeningHours": [40.0, 45.0, 38.0],
        "TimeIndex": [1, 5, 7],
        "StoreID": [85321, 73452, 76321],
        "DeptID": [6, 9, 15],
        "HoursOwn": [12987, 32488, 99234],
        "HoursLease": [322, 32, 95],
        "Turnover": [323222, 5437832, 54328895],
        "Area(m2)": [120.0, 95.0, 210.0],
        "SalesUnits": [0.0, 0.0, 0.0],
    })

    print("\n📥 Unprocessed Incoming Request Payload:")
    print(new_raw_payload)

    outputs = engine.predict(new_raw_payload)

    print("\n📤 Generated Regression Predictions:")
    for idx, pred in enumerate(outputs):
        print(f" ➔ Row {idx+1} ({new_raw_payload['id'].iloc[idx]}): {pred:.4f}")
