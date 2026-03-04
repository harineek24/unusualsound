"""
Training loop for the anomaly detection autoencoder.

Trains only on normal data — the model learns to reconstruct normal patterns.
Anomalies are detected by high reconstruction error at inference time.
"""

import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

from src.dataset import find_audio_files, create_dataloaders
from src.features import process_file_list, normalize_features
from src.model import build_model, count_parameters


def train_epoch(model, loader, optimizer, criterion, device):
    """Run one training epoch."""
    model.train()
    total_loss = 0
    n_batches = 0

    for batch in loader:
        if isinstance(batch, (list, tuple)):
            x = batch[0].to(device)
        else:
            x = batch.to(device)

        optimizer.zero_grad()
        x_hat = model(x)
        loss = criterion(x_hat, x)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches


def validate(model, loader, criterion, device):
    """Run validation and return average loss."""
    model.eval()
    total_loss = 0
    n_batches = 0

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                x = batch[0].to(device)
            else:
                x = batch.to(device)

            x_hat = model(x)
            loss = criterion(x_hat, x)
            total_loss += loss.item()
            n_batches += 1

    return total_loss / n_batches


def compute_reconstruction_errors(model, loader, device):
    """Compute per-sample reconstruction error (MSE).

    Returns:
        errors: numpy array of shape (N,) with MSE per sample.
        labels: numpy array of shape (N,) with labels if available, else None.
    """
    model.eval()
    errors = []
    labels = []

    with torch.no_grad():
        for batch in loader:
            if isinstance(batch, (list, tuple)):
                x = batch[0].to(device)
                if len(batch) > 1:
                    labels.append(batch[1].numpy())
            else:
                x = batch.to(device)

            x_hat = model(x)
            # Per-sample MSE: mean over feature dims
            mse = ((x_hat - x) ** 2).mean(dim=(1, 2)).cpu().numpy()
            errors.append(mse)

    errors = np.concatenate(errors)
    labels = np.concatenate(labels) if labels else None
    return errors, labels


def train(config: dict, data_dir: str = None):
    """Full training pipeline.

    Args:
        config: Configuration dict (loaded from YAML).
        data_dir: Override data directory.

    Returns:
        Dict with trained model, training history, normalization stats, threshold.
    """
    # Setup
    seed = config["training"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Data paths
    if data_dir is None:
        data_dir = config["data"]["data_dir"]
    machine_type = config["data"]["machine_type"]
    machine_id = config["data"]["machine_id"]

    # Find audio files
    files = find_audio_files(data_dir, machine_type, machine_id)

    # Extract features
    feat_cfg = config["features"]
    feature_kwargs = {
        "n_fft": feat_cfg["n_fft"],
        "hop_length": feat_cfg["hop_length"],
    }
    if feat_cfg["type"] == "mel_spectrogram":
        feature_kwargs["n_mels"] = feat_cfg["n_mels"]
    elif feat_cfg["type"] == "mfcc":
        feature_kwargs["n_mfcc"] = feat_cfg["n_mfcc"]

    print("\nExtracting features from normal files...")
    normal_features = process_file_list(
        files["normal"],
        sr=config["data"]["sample_rate"],
        duration=config["data"].get("duration"),
        feature_type=feat_cfg["type"],
        max_frames=feat_cfg["max_frames"],
        **feature_kwargs,
    )

    print("Extracting features from anomaly files...")
    anomaly_features = process_file_list(
        files["anomaly"],
        sr=config["data"]["sample_rate"],
        duration=config["data"].get("duration"),
        feature_type=feat_cfg["type"],
        max_frames=feat_cfg["max_frames"],
        **feature_kwargs,
    )

    # Normalize (fit on normal data only)
    normal_features, mean, std = normalize_features(normal_features)
    anomaly_features, _, _ = normalize_features(anomaly_features, mean, std)

    # Create dataloaders
    loaders = create_dataloaders(
        normal_features,
        anomaly_features,
        val_split=config["training"]["val_split"],
        batch_size=config["training"]["batch_size"],
        seed=seed,
    )

    # Build model
    model = build_model(config)
    model = model.to(device)
    param_info = count_parameters(model)
    print(f"\nModel: {config['model']['type']}")
    print(f"  Parameters: {param_info['total_params']:,}")
    print(f"  Size: {param_info['size_kb']:.1f} KB")

    # Training setup
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5,
    )

    # Training loop
    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    print(f"\nTraining for up to {config['training']['epochs']} epochs...")
    for epoch in range(config["training"]["epochs"]):
        t0 = time.time()

        train_loss = train_epoch(model, loaders["train"], optimizer, criterion, device)
        val_loss = validate(model, loaders["val"], criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        elapsed = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"  Epoch {epoch+1:3d}/{config['training']['epochs']} | "
            f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | "
            f"LR: {lr:.6f} | {elapsed:.1f}s"
        )

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= config["training"]["patience"]:
                print(f"  Early stopping at epoch {epoch+1}")
                break

    # Restore best model
    model.load_state_dict(best_state)

    # Compute anomaly threshold from training reconstruction errors
    train_errors, _ = compute_reconstruction_errors(model, loaders["train"], device)
    threshold_pct = config["evaluation"]["threshold_percentile"]
    threshold = np.percentile(train_errors, threshold_pct)
    print(f"\nAnomaly threshold ({threshold_pct}th percentile of training errors): {threshold:.6f}")

    # Save model
    save_dir = Path("models")
    save_dir.mkdir(exist_ok=True)
    model_path = save_dir / "autoencoder.pth"
    torch.save({
        "model_state_dict": model.state_dict(),
        "config": config,
        "threshold": threshold,
        "norm_mean": mean,
        "norm_std": std,
        "param_info": param_info,
    }, model_path)
    print(f"Model saved to {model_path}")

    return {
        "model": model,
        "history": history,
        "threshold": threshold,
        "norm_mean": mean,
        "norm_std": std,
        "loaders": loaders,
        "device": device,
        "param_info": param_info,
    }


def main():
    """Entry point for training script."""
    import argparse

    parser = argparse.ArgumentParser(description="Train anomaly detection autoencoder")
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                        help="Path to config file")
    parser.add_argument("--data-dir", type=str, default=None,
                        help="Override data directory")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    train(config, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
