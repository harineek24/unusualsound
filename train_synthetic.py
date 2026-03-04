"""
Train the autoencoder on synthetic audio data.

Generates diverse normal machine sounds, trains the Conv1D autoencoder,
computes anomaly threshold from anomaly samples, and saves the checkpoint
in the format expected by streamlit_app.py.
"""

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.model import build_model, count_parameters
from src.features import extract_mel_spectrogram, pad_or_crop, normalize_features
from src.demo_samples import generate_machine_hum, generate_anomaly_sound


def generate_training_data(sr=16000, duration=10.0, n_normal=150, n_anomaly=30):
    """Generate diverse synthetic samples for training."""
    normal_audios = []
    anomaly_audios = []

    # Vary fundamental frequency, harmonics, noise, seeds to get broad diversity
    rng = np.random.RandomState(123)
    fundamentals = np.concatenate([
        np.linspace(60, 300, n_normal // 2),
        rng.uniform(80, 250, n_normal - n_normal // 2),
    ])
    rng.shuffle(fundamentals)
    for i in range(n_normal):
        audio = generate_machine_hum(
            sr=sr,
            duration=duration,
            fundamental=fundamentals[i],
            n_harmonics=rng.randint(3, 9),
            noise_level=rng.uniform(0.01, 0.12),
            seed=i,
        )
        normal_audios.append(audio)

    # Generate anomalies across all types
    anomaly_types = ["clicks", "rattle", "imbalance", "friction"]
    for i in range(n_anomaly):
        atype = anomaly_types[i % len(anomaly_types)]
        audio = generate_anomaly_sound(
            sr=sr,
            duration=duration,
            fundamental=rng.uniform(80, 250),
            anomaly_type=atype,
            seed=2000 + i,
        )
        anomaly_audios.append(audio)

    return normal_audios, anomaly_audios


def extract_all_features(audios, config):
    """Extract mel spectrograms from a list of audio arrays."""
    feat_cfg = config["features"]
    features = []
    for audio in audios:
        mel = extract_mel_spectrogram(
            audio,
            sr=config["data"]["sample_rate"],
            n_fft=feat_cfg["n_fft"],
            hop_length=feat_cfg["hop_length"],
            n_mels=feat_cfg["n_mels"],
        )
        mel = pad_or_crop(mel, feat_cfg["max_frames"])
        features.append(mel)
    return np.stack(features, axis=0)


def train():
    # Load config
    with open("configs/default.yaml") as f:
        config = yaml.safe_load(f)

    sr = config["data"]["sample_rate"]
    duration = config["data"]["duration"]

    print("Generating synthetic training data...")
    normal_audios, anomaly_audios = generate_training_data(
        sr=sr, duration=duration, n_normal=150, n_anomaly=30,
    )

    print("Extracting features...")
    normal_features = extract_all_features(normal_audios, config)
    anomaly_features = extract_all_features(anomaly_audios, config)
    print(f"  Normal: {normal_features.shape}, Anomaly: {anomaly_features.shape}")

    # Normalize (fit on normal only)
    normal_norm, norm_mean, norm_std = normalize_features(normal_features)
    anomaly_norm, _, _ = normalize_features(anomaly_features, norm_mean, norm_std)

    # Train/val split
    n = len(normal_norm)
    indices = np.random.RandomState(42).permutation(n)
    val_size = max(1, int(n * 0.1))
    val_idx, train_idx = indices[:val_size], indices[val_size:]

    train_data = torch.FloatTensor(normal_norm[train_idx])
    val_data = torch.FloatTensor(normal_norm[val_idx])

    train_loader = torch.utils.data.DataLoader(train_data, batch_size=16, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=16)

    # Build model
    model = build_model(config)
    param_info = count_parameters(model)
    print(f"Model: {param_info['total_params']:,} params, {param_info['size_kb']:.1f} KB")

    # Training
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["learning_rate"],
        weight_decay=config["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=5, mode="min",
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None
    patience_counter = 0
    patience = config["training"]["patience"]
    epochs = config["training"]["epochs"]

    print(f"\nTraining for up to {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch)
        train_loss /= len(train_data)

        # Validate
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                recon = model(batch)
                loss = criterion(recon, batch)
                val_loss += loss.item() * len(batch)
        val_loss /= len(val_data)

        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  train={train_loss:.6f}  val={val_loss:.6f}  lr={lr:.2e}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Restore best
    model.load_state_dict(best_state)
    model.eval()

    # Compute threshold from training reconstruction errors
    print("\nComputing anomaly threshold...")
    all_errors = []
    with torch.no_grad():
        for batch in train_loader:
            recon = model(batch)
            errors = ((batch - recon) ** 2).mean(dim=(1, 2))
            all_errors.extend(errors.numpy().tolist())

    # Also check anomaly errors for reference
    anomaly_tensor = torch.FloatTensor(anomaly_norm)
    with torch.no_grad():
        anomaly_recon = model(anomaly_tensor)
        anomaly_errors = ((anomaly_tensor - anomaly_recon) ** 2).mean(dim=(1, 2)).numpy()

    threshold_pct = config["evaluation"]["threshold_percentile"]
    threshold = float(np.percentile(all_errors, threshold_pct))

    normal_mean_err = np.mean(all_errors)
    anomaly_mean_err = np.mean(anomaly_errors)
    anomaly_detected = (anomaly_errors > threshold).sum()
    print(f"  Normal mean error:  {normal_mean_err:.6f}")
    print(f"  Anomaly mean error: {anomaly_mean_err:.6f}")
    print(f"  Threshold (p{threshold_pct}):   {threshold:.6f}")
    print(f"  Anomalies detected: {anomaly_detected}/{len(anomaly_errors)}")

    # Save checkpoint
    import os
    os.makedirs("models", exist_ok=True)

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": config,
        "threshold": threshold,
        "norm_mean": norm_mean,
        "norm_std": norm_std,
        "param_info": param_info,
    }
    torch.save(checkpoint, "models/autoencoder.pth")
    pth_size = os.path.getsize("models/autoencoder.pth") / 1024
    print(f"\nSaved models/autoencoder.pth ({pth_size:.1f} KB)")

    # Export ONNX
    from src.convert import export_onnx
    n_mels = config["features"]["n_mels"]
    max_frames = config["features"]["max_frames"]
    onnx_info = export_onnx(model, (1, n_mels, max_frames))
    print(f"Saved {onnx_info['path']} ({onnx_info['size_kb']:.1f} KB)")

    print("\nDone! The Streamlit app will now load the trained model.")


if __name__ == "__main__":
    train()
