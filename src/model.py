"""
Autoencoder architectures for anomaly detection.

Two variants:
1. DenseAutoencoder — fully connected, very small footprint.
2. Conv1DAutoencoder — 1D convolutions over time axis, better for spectral features.

Both are intentionally lightweight (<100KB parameters) for edge deployment.
"""

import torch
import torch.nn as nn


class DenseAutoencoder(nn.Module):
    """Simple fully-connected autoencoder.

    Flattens (feature_dim, T) input, encodes to latent_dim, then decodes.
    """

    def __init__(self, input_dim: int, latent_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        hidden = input_dim // 4

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, input_dim),
        )

    def forward(self, x):
        # x: (batch, feature_dim, T) -> flatten to (batch, feature_dim * T)
        batch_size = x.shape[0]
        x_flat = x.view(batch_size, -1)
        z = self.encoder(x_flat)
        x_hat = self.decoder(z)
        return x_hat.view(x.shape)


class Conv1DAutoencoder(nn.Module):
    """1D convolutional autoencoder operating on the time axis.

    Input shape: (batch, n_mels, T)
    The n_mels dimension acts as channels for 1D convolutions over T.
    """

    def __init__(
        self,
        in_channels: int = 128,
        encoder_channels: list = None,
        decoder_channels: list = None,
        latent_dim: int = 32,
        kernel_size: int = 7,
        dropout: float = 0.1,
    ):
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [64, 32]
        if decoder_channels is None:
            decoder_channels = [32, 64]

        # Encoder: progressively reduce channels
        enc_layers = []
        ch_in = in_channels
        for ch_out in encoder_channels:
            enc_layers.extend([
                nn.Conv1d(ch_in, ch_out, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(ch_out),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            ch_in = ch_out
        self.encoder_conv = nn.Sequential(*enc_layers)

        # Bottleneck: adaptive pool -> linear -> linear -> upsample
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc_encode = nn.Linear(encoder_channels[-1], latent_dim)
        self.fc_decode = nn.Linear(latent_dim, decoder_channels[0])

        # Decoder: progressively restore channels
        dec_layers = []
        ch_in = decoder_channels[0]
        for ch_out in decoder_channels[1:]:
            dec_layers.extend([
                nn.Conv1d(ch_in, ch_out, kernel_size, padding=kernel_size // 2),
                nn.BatchNorm1d(ch_out),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            ch_in = ch_out

        # Final layer: reconstruct original channels, no activation
        dec_layers.append(nn.Conv1d(ch_in, in_channels, kernel_size, padding=kernel_size // 2))
        self.decoder_conv = nn.Sequential(*dec_layers)

        self._latent_dim = latent_dim

    def forward(self, x):
        """
        Args:
            x: (batch, n_mels, T)
        Returns:
            x_hat: (batch, n_mels, T) reconstruction
        """
        T = x.shape[2]

        # Encode
        h = self.encoder_conv(x)         # (B, enc[-1], T)
        h_pool = self.pool(h).squeeze(2)  # (B, enc[-1])
        z = self.fc_encode(h_pool)        # (B, latent_dim)

        # Decode
        h_dec = self.fc_decode(z)         # (B, dec[0])
        h_dec = h_dec.unsqueeze(2).expand(-1, -1, T)  # (B, dec[0], T)
        x_hat = self.decoder_conv(h_dec)  # (B, n_mels, T)

        return x_hat

    def encode(self, x):
        """Extract latent representation."""
        h = self.encoder_conv(x)
        h_pool = self.pool(h).squeeze(2)
        return self.fc_encode(h_pool)


def build_model(config: dict) -> nn.Module:
    """Factory function to create model from config.

    Args:
        config: Full config dict with 'model' and 'features' sections.

    Returns:
        nn.Module instance.
    """
    model_cfg = config["model"]
    feat_cfg = config["features"]

    model_type = model_cfg["type"]

    if model_type == "dense_autoencoder":
        n_mels = feat_cfg.get("n_mels", 128)
        max_frames = feat_cfg.get("max_frames", 313)
        input_dim = n_mels * max_frames
        return DenseAutoencoder(
            input_dim=input_dim,
            latent_dim=model_cfg.get("latent_dim", 32),
            dropout=model_cfg.get("dropout", 0.1),
        )
    elif model_type == "conv1d_autoencoder":
        return Conv1DAutoencoder(
            in_channels=feat_cfg.get("n_mels", 128),
            encoder_channels=model_cfg.get("encoder_channels", [64, 32]),
            decoder_channels=model_cfg.get("decoder_channels", [32, 64]),
            latent_dim=model_cfg.get("latent_dim", 32),
            kernel_size=model_cfg.get("kernel_size", 7),
            dropout=model_cfg.get("dropout", 0.1),
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def count_parameters(model: nn.Module) -> dict:
    """Count model parameters and estimate size.

    Returns:
        Dict with 'total_params', 'trainable_params', 'size_kb'.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # Float32: 4 bytes per param
    size_kb = total * 4 / 1024

    return {
        "total_params": total,
        "trainable_params": trainable,
        "size_kb": round(size_kb, 2),
        "size_mb": round(size_kb / 1024, 4),
    }
