"""Tests for dimensionality reduction module (reduce, Autoencoder, AutoencoderTransformer)."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.dim_reduction import Autoencoder, AutoencoderTransformer, reduce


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


class TestReducePCA(unittest.TestCase):

    def test_output_shape(self):
        X_train = np.random.randn(50, 10).astype(np.float64)
        X_test = np.random.randn(20, 10).astype(np.float64)
        cfg = _make_config("pca", n_components=3)

        Xtr, Xte, method, _ = reduce(X_train, X_test, cfg)

        self.assertEqual(method, "pca")
        self.assertEqual(Xtr.shape, (50, 3))
        self.assertEqual(Xte.shape, (20, 3))

    def test_reducer_is_fitted(self):
        from sklearn.decomposition import PCA
        X_train = np.random.randn(30, 8).astype(np.float64)
        X_test = np.random.randn(10, 8).astype(np.float64)
        cfg = _make_config("pca", n_components=4)

        Xtr, _, _, reducer = reduce(X_train, X_test, cfg)
        self.assertIsInstance(reducer, PCA)
        self.assertEqual(Xtr.shape, (30, 4))

    def test_n_components_clamped_to_min(self):
        """n_components is clamped to min(n_samples, n_features)."""
        X_train = np.random.randn(5, 4).astype(np.float64)
        X_test = np.random.randn(2, 4).astype(np.float64)
        cfg = _make_config("pca", n_components=10)

        Xtr, _, _, _ = reduce(X_train, X_test, cfg)
        self.assertEqual(Xtr.shape, (5, 4))


class TestReduceSVD(unittest.TestCase):

    def test_output_shape(self):
        X_train = np.random.randn(40, 10).astype(np.float64)
        X_test = np.random.randn(15, 10).astype(np.float64)
        cfg = _make_config("svd", n_components=4)

        Xtr, Xte, method, _ = reduce(X_train, X_test, cfg)

        self.assertEqual(method, "svd")
        self.assertEqual(Xtr.shape, (40, 4))
        self.assertEqual(Xte.shape, (15, 4))

    def test_reducer_is_truncated_svd(self):
        from sklearn.decomposition import TruncatedSVD
        X_train = np.random.randn(30, 8).astype(np.float64)
        X_test = np.random.randn(10, 8).astype(np.float64)
        cfg = _make_config("svd", n_components=4)

        _, _, _, reducer = reduce(X_train, X_test, cfg)
        self.assertIsInstance(reducer, TruncatedSVD)


class TestReduceGaussian(unittest.TestCase):

    def test_output_shape(self):
        X_train = np.random.randn(40, 10).astype(np.float64)
        X_test = np.random.randn(15, 10).astype(np.float64)
        cfg = _make_config("Gaussian", n_components=3)

        Xtr, Xte, method, _ = reduce(X_train, X_test, cfg)

        self.assertEqual(method, "Gaussian")
        self.assertEqual(Xtr.shape, (40, 3))
        self.assertEqual(Xte.shape, (15, 3))

    def test_reducer_is_gaussian_random_projection(self):
        from sklearn.random_projection import GaussianRandomProjection
        X_train = np.random.randn(30, 8).astype(np.float64)
        X_test = np.random.randn(10, 8).astype(np.float64)
        cfg = _make_config("Gaussian", n_components=4)

        _, _, _, reducer = reduce(X_train, X_test, cfg)
        self.assertIsInstance(reducer, GaussianRandomProjection)


class TestReduceSparse(unittest.TestCase):

    def test_output_shape(self):
        X_train = np.random.randn(40, 10).astype(np.float64)
        X_test = np.random.randn(15, 10).astype(np.float64)
        cfg = _make_config("Sparse", n_components=3)

        Xtr, Xte, method, _ = reduce(X_train, X_test, cfg)

        self.assertEqual(method, "Sparse")
        self.assertEqual(Xtr.shape, (40, 3))
        self.assertEqual(Xte.shape, (15, 3))

    def test_reducer_is_gaussian_random_projection(self):
        from sklearn.random_projection import SparseRandomProjection
        X_train = np.random.randn(30, 8).astype(np.float64)
        X_test = np.random.randn(10, 8).astype(np.float64)
        cfg = _make_config("Sparse", n_components=4)

        _, _, _, reducer = reduce(X_train, X_test, cfg)
        self.assertIsInstance(reducer, SparseRandomProjection)


class TestReduceAutoencoder(unittest.TestCase):

    def test_output_shape(self):
        X_train = np.random.randn(100, 10).astype(np.float32)
        X_test = np.random.randn(30, 10).astype(np.float32)
        cfg = _make_config("autoencoder", n_components=3)

        Xtr, Xte, method, _ = reduce(X_train, X_test, cfg)

        self.assertEqual(method, "autoencoder")
        self.assertEqual(Xtr.shape, (100, 3))
        self.assertEqual(Xte.shape, (30, 3))

    def test_no_nans_in_output(self):
        X_train = np.random.randn(60, 8).astype(np.float32)
        X_test = np.random.randn(20, 8).astype(np.float32)
        cfg = _make_config("autoencoder", n_components=2)

        Xtr, Xte, _, _ = reduce(X_train, X_test, cfg)
        Xtr = np.asarray(Xtr, dtype=np.float32)
        Xte = np.asarray(Xte, dtype=np.float32)
        self.assertFalse(np.isnan(Xtr).any())
        self.assertFalse(np.isnan(Xte).any())

    def test_returns_model(self):
        X_train = np.random.randn(50, 6).astype(np.float32)
        X_test = np.random.randn(10, 6).astype(np.float32)
        cfg = _make_config("autoencoder", n_components=2)

        _, _, _, model = reduce(X_train, X_test, cfg)
        self.assertIsInstance(model, Autoencoder)


class TestReduceUnknownMethod(unittest.TestCase):

    def test_raises_value_error(self):
        X_train = np.random.randn(20, 5).astype(np.float64)
        X_test = np.random.randn(5, 5).astype(np.float64)
        cfg = _make_config("nonexistent")

        with self.assertRaises(ValueError) as ctx:
            reduce(X_train, X_test, cfg)
        self.assertIn("nonexistent", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
