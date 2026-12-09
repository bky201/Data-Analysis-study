# conftest.py
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
from unittest.mock import MagicMock

# ── Stub torch with real Tensor class + pre-registered submodules ──
# torch_mock = MagicMock()
# torch_mock.Tensor = type("Tensor", (), {})
# torch_mock.__version__ = "2.0.0"
# sys.modules["torch"] = torch_mock

# # Pre-register submodules so `import torch.nn as nn` works
# for _sub in ["nn", "optim", "utils", "utils.data", "autograd", "tensor"]:
#     sys.modules[f"torch.{_sub}"] = getattr(torch_mock, _sub.split(".")[-1]) \
#         if "." not in _sub else getattr(getattr(torch_mock, _sub.split(".")[0]), _sub.split(".")[1])

if "xgboost" not in sys.modules:
    sys.modules["xgboost"] = MagicMock()


@pytest.fixture(scope="session")
def config():
    import yaml
    return yaml.safe_load(Path("config/config.yaml").read_text())


@pytest.fixture
def sample_df():
    np.random.seed(42)
    n = 100
    df = pd.DataFrame({
        "feature_a": np.random.randn(n),
        "feature_b": np.random.randn(n),
        "feature_c": np.random.randint(0, 10, n).astype(float),
        "target": np.random.randn(n),
        "id": range(n),
    })
    df.loc[:10, "feature_a"] = np.nan
    df.loc[:5, "feature_b"] = np.nan
    return df


@pytest.fixture
def tmp_raw_path(tmp_path):
    p = tmp_path / "raw.csv"
    p.write_text("feature_a,feature_b,target,id\n1.0,2.0,0.5,1\n,2.0,0.6,2\n3.0,,0.7,3\n")
    return p


@pytest.fixture
def tiny_config():
    return {
        "scaling": {"method": "zscore"},
        "dim_reduction": {
            "method": "pca",
            "n_components": 2,
            "autoencoder": {"hidden_dims": [8], "epochs": 5, "lr": 0.01, "batch_size": 16},
        },
        "models": {
            "xgboost": {"n_estimators": 10, "max_depth": 2, "learning_rate": 0.1},
            "random_forest": {"n_estimators": 10, "max_depth": 3},
            "mlp": {"hidden_layers": [8], "epochs": 5, "lr": 0.01},
        },
        "imputation": {"n_imputations": 2, "max_iter": 5},
    }

# Stub keras (imported at top of main.py, not needed for tests)
if "keras" not in sys.modules:
    sys.modules["keras"] = MagicMock()
