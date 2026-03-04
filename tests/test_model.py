"""Tests for model architectures."""

import torch
import numpy as np
from src.model import DenseAutoencoder, Conv1DAutoencoder, build_model, count_parameters


def test_dense_autoencoder_forward():
    """Dense autoencoder preserves input shape."""
    n_mels, T = 128, 313
    model = DenseAutoencoder(input_dim=n_mels * T, latent_dim=32)
    x = torch.randn(4, n_mels, T)
    out = model(x)
    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"


def test_conv1d_autoencoder_forward():
    """Conv1D autoencoder preserves input shape."""
    model = Conv1DAutoencoder(
        in_channels=128,
        encoder_channels=[64, 32],
        decoder_channels=[32, 64],
        latent_dim=32,
        kernel_size=7,
    )
    x = torch.randn(4, 128, 313)
    out = model(x)
    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"


def test_conv1d_encode():
    """Encoder produces correct latent dimension."""
    model = Conv1DAutoencoder(in_channels=128, latent_dim=16)
    x = torch.randn(2, 128, 313)
    z = model.encode(x)
    assert z.shape == (2, 16), f"Expected (2, 16), got {z.shape}"


def test_build_model_conv1d():
    """build_model creates Conv1D autoencoder from config."""
    config = {
        "model": {
            "type": "conv1d_autoencoder",
            "encoder_channels": [64, 32],
            "decoder_channels": [32, 64],
            "latent_dim": 32,
            "kernel_size": 7,
            "dropout": 0.1,
        },
        "features": {
            "n_mels": 128,
            "max_frames": 313,
        },
    }
    model = build_model(config)
    assert isinstance(model, Conv1DAutoencoder)


def test_build_model_dense():
    """build_model creates Dense autoencoder from config."""
    config = {
        "model": {
            "type": "dense_autoencoder",
            "latent_dim": 32,
            "dropout": 0.1,
        },
        "features": {
            "n_mels": 128,
            "max_frames": 313,
        },
    }
    model = build_model(config)
    assert isinstance(model, DenseAutoencoder)


def test_model_size_under_limit():
    """Model should be small enough for edge deployment (<500KB float32)."""
    model = Conv1DAutoencoder(
        in_channels=128,
        encoder_channels=[64, 32],
        decoder_channels=[32, 64],
        latent_dim=32,
    )
    info = count_parameters(model)
    assert info["size_kb"] < 500, f"Model too large: {info['size_kb']} KB"


def test_count_parameters():
    """count_parameters returns correct structure."""
    model = Conv1DAutoencoder(in_channels=64, latent_dim=16)
    info = count_parameters(model)
    assert "total_params" in info
    assert "size_kb" in info
    assert info["total_params"] > 0
