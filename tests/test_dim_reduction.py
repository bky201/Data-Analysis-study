"""Tests for dimensionality reduction module (reduce, Autoencoder, AutoencoderTransformer)."""

import sys
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

from src.dim_reduction import Autoencoder, AutoencoderTransformer, reduce

# Detect if torch is a mock (from conftest.py)
_torch_is_mocked = isinstance(sys.modules.get("torch"), MagicMock)


def _make_config(method: str, n_components: int = 4, **ae_overrides) -> dict:
    """Build a minimal config dict for the reduce() function."""
    ae_cfg = {
        "hidden_dims": [8],
        "epochs": 5,
        "lr": 1e-3,
        "batch_size": 32,
        "patience": 3,
        "min_delta": 1e-4,
        "val_fraction": 0.1,
        "max_train_rows": 200,
    }
    ae_cfg.update(ae_overrides)
    return {
        "dim_reduction": {
            "method": method,
            "n_components": n_components,
            "autoencoder": ae_cfg,
        }
    }


class TestReducePCA:

    def test_output_shape(self):
        X_train = np.random.randn(50, 10).astype(np.float64)
        X_test = np.random.randn(20, 10).astype(np.float64)
        cfg = _make_config("pca", n_components=3)

        Xtr, Xte, method, reducer = reduce(X_train, X_test, cfg)

        assert method == "pca"
        assert Xtr.shape == (50, 3)
        assert Xte.shape == (20, 3)

    def test_reducer_is_fitted(self):
        from sklearn.decomposition import PCA
        X_train = np.random.randn(30, 8).astype(np.float64)
        X_test = np.random.randn(10, 8).astype(np.float64)
        cfg = _make_config("pca", n_components=4)

        Xtr, Xte, _, reducer = reduce(X_train, X_test, cfg)
        assert isinstance(reducer, PCA)
        assert Xtr.shape == (30, 4)

    def test_n_components_clamped_to_min(self):
        """n_components is clamped to min(n_samples, n_features)."""
        X_train = np.random.randn(5, 4).astype(np.float64)
        X_test = np.random.randn(2, 4).astype(np.float64)
        cfg = _make_config("pca", n_components=10)  # > min(5,4)=4

        Xtr, Xte, _, _ = reduce(X_train, X_test, cfg)
        assert Xtr.shape == (5, 4)


class TestReduceSVD:

    def test_output_shape(self):
        X_train = np.random.randn(40, 10).astype(np.float64)
        X_test = np.random.randn(15, 10).astype(np.float64)
        cfg = _make_config("svd", n_components=4)

        Xtr, Xte, method, reducer = reduce(X_train, X_test, cfg)

        assert method == "svd"
        assert Xtr.shape == (40, 4)
        assert Xte.shape == (15, 4)

    def test_reducer_is_truncated_svd(self):
        from sklearn.decomposition import TruncatedSVD
        X_train = np.random.randn(30, 8).astype(np.float64)
        X_test = np.random.randn(10, 8).astype(np.float64)
        cfg = _make_config("svd", n_components=4)

        _, _, _, reducer = reduce(X_train, X_test, cfg)
        assert isinstance(reducer, TruncatedSVD)


class TestReduceGaussian:

    def test_output_shape(self):
        X_train = np.random.randn(40, 10).astype(np.float64)
        X_test = np.random.randn(15, 10).astype(np.float64)
        cfg = _make_config("Gaussian", n_components=3)

        Xtr, Xte, method, reducer = reduce(X_train, X_test, cfg)

        assert method == "Gaussian"
        assert Xtr.shape == (40, 3)
        assert Xte.shape == (15, 3)

    def test_reducer_is_gaussian_random_projection(self):
        from sklearn.random_projection import GaussianRandomProjection
        X_train = np.random.randn(30, 8).astype(np.float64)
        X_test = np.random.randn(10, 8).astype(np.float64)
        cfg = _make_config("Gaussian", n_components=4)

        _, _, _, reducer = reduce(X_train, X_test, cfg)
        assert isinstance(reducer, GaussianRandomProjection)


class TestReduceSparse:

    def test_output_shape(self):
        X_train = np.random.randn(40, 10).astype(np.float64)
        X_test = np.random.randn(15, 10).astype(np.float64)
        cfg = _make_config("Sparse", n_components=3)

        Xtr, Xte, method, reducer = reduce(X_train, X_test, cfg)

        assert method == "Sparse"
        assert Xtr.shape == (40, 3)
        assert Xte.shape == (15, 3)

    def test_reducer_is_sparse_random_projection(self):
        from sklearn.random_projection import SparseRandomProjection
        X_train = np.random.randn(30, 8).astype(np.float64)
        X_test = np.random.randn(10, 8).astype(np.float64)
        cfg = _make_config("Sparse", n_components=4)

        _, _, _, reducer = reduce(X_train, X_test, cfg)
        assert isinstance(reducer, SparseRandomProjection)


class TestReduceAutoencoder:

    def test_output_shape(self):
        n_train, n_test, n_feat, n_comp = 100, 30, 10, 3
        X_train = np.random.randn(n_train, n_feat).astype(np.float32)
        X_test = np.random.randn(n_test, n_feat).astype(np.float32)
        cfg = _make_config("autoencoder", n_components=n_comp)

        X_train_enc = np.random.randn(n_train, n_comp).astype(np.float32)

        def fake_encode(x):
            return x[:, :n_comp]

        with patch("src.dim_reduction._fit_autoencoder",
                   return_value=(X_train_enc, fake_encode, 5, MagicMock())):
            Xtr, Xte, method, model = reduce(X_train, X_test, cfg)

        assert method == "autoencoder"
        assert Xtr.shape == (n_train, n_comp)
        assert Xte.shape == (n_test, n_comp)

    def test_no_nans_in_output(self):
        """reduce() with autoencoder → no NaNs in output."""
        n_train, n_test, n_feat, n_comp = 20, 5, 4, 2
        X_train = np.random.default_rng(42).standard_normal((n_train, n_feat))
        X_test = np.random.default_rng(42).standard_normal((n_test, n_feat))

        cfg = {
            "dim_reduction": {
                "method": "autoencoder",
                "n_components": n_comp,
                "autoencoder": {"hidden_dims": [8], "epochs": 2, "lr": 0.01, "batch_size": 16},
            }
        }

        X_train_enc = np.random.default_rng(0).standard_normal((n_train, n_comp))

        def fake_encode(x):
            return x[:, :n_comp]

        with patch("src.dim_reduction._fit_autoencoder",
                   return_value=(X_train_enc, fake_encode, 2, MagicMock())):
            Xtr, Xte, _, _ = reduce(X_train, X_test, cfg)

        assert not np.any(np.isnan(Xtr))
        assert not np.any(np.isnan(Xte)) # type: ignore[call-overload]
        assert Xtr.shape == (n_train, n_comp)
        assert Xte.shape == (n_test, n_comp)

    def test_returns_model(self):
        n_train, n_test, n_feat, n_comp = 50, 10, 6, 2
        X_train = np.random.randn(n_train, n_feat).astype(np.float32)
        X_test = np.random.randn(n_test, n_feat).astype(np.float32)
        cfg = _make_config("autoencoder", n_components=n_comp)

        X_train_enc = np.random.randn(n_train, n_comp).astype(np.float32)
        fake_model = MagicMock()

        def fake_encode(x):
            return x[:, :n_comp]

        with patch("src.dim_reduction._fit_autoencoder",
                   return_value=(X_train_enc, fake_encode, 5, fake_model)):
            _, _, _, model = reduce(X_train, X_test, cfg)

        assert model is fake_model


class TestReduceUnknownMethod:

    def test_raises_value_error(self):
        X_train = np.random.randn(20, 5).astype(np.float64)
        X_test = np.random.randn(5, 5).astype(np.float64)
        cfg = _make_config("nonexistent")

        with pytest.raises(ValueError, match="nonexistent"):
            reduce(X_train, X_test, cfg)


@pytest.mark.skipif(_torch_is_mocked, reason="Requires real torch (not mocked)")
class TestAutoencoder:

    def test_forward_output_shape(self):
        import torch
        ae = Autoencoder(input_dim=10, hidden_dims=[8, 4], bottleneck_dim=3)
        x = torch.randn(16, 10)
        out = ae(x)
        assert out.shape == (16, 10)

    def test_encode_output_shape(self):
        import torch
        ae = Autoencoder(input_dim=10, hidden_dims=[8, 4], bottleneck_dim=3)
        x = torch.randn(16, 10)
        z = ae.encode(x)
        assert z.shape == (16, 3)

    def test_single_hidden_layer(self):
        import torch
        ae = Autoencoder(input_dim=5, hidden_dims=[4], bottleneck_dim=2)
        x = torch.randn(8, 5)
        assert ae(x).shape == (8, 5)
        assert ae.encode(x).shape == (8, 2)


@pytest.mark.skipif(_torch_is_mocked, reason="Requires real torch (not mocked)")
class TestAutoencoderTransformer:

    def test_transform_output_shape(self):
        ae = Autoencoder(input_dim=10, hidden_dims=[8], bottleneck_dim=3)
        transformer = AutoencoderTransformer(model=ae)
        X = np.random.randn(12, 10).astype(np.float32)
        result = transformer.transform(X)
        assert result.shape == (12, 3)

    def test_fit_returns_self(self):
        ae = Autoencoder(input_dim=5, hidden_dims=[4], bottleneck_dim=2)
        transformer = AutoencoderTransformer(model=ae)
        X = np.random.randn(10, 5).astype(np.float32)
        assert transformer.fit(X) is transformer

    def test_get_set_params(self):
        ae = Autoencoder(input_dim=5, hidden_dims=[4], bottleneck_dim=2)
        transformer = AutoencoderTransformer(model=ae)
        params = transformer.get_params()
        assert "model" in params
        assert params["model"] is ae
