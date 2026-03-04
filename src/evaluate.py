"""
Evaluation and visualization for anomaly detection.

Computes metrics (AUC, F1, precision, recall) on test data and generates
diagnostic plots: ROC curve, reconstruction error distributions, and
example spectrogram comparisons.
"""

import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_auc_score, roc_curve, f1_score,
    precision_score, recall_score, confusion_matrix,
    classification_report,
)

from src.train import compute_reconstruction_errors


def evaluate_model(model, test_loader, threshold, device):
    """Evaluate model on test set.

    Args:
        model: Trained autoencoder.
        test_loader: DataLoader with (features, labels).
        threshold: Anomaly threshold.
        device: torch device.

    Returns:
        Dict with metrics and raw data.
    """
    errors, labels = compute_reconstruction_errors(model, test_loader, device)

    if labels is None:
        print("No labels available for evaluation.")
        return {"errors": errors}

    # Predictions: error > threshold => anomaly (1)
    predictions = (errors > threshold).astype(int)

    # Metrics
    auc = roc_auc_score(labels, errors)
    f1 = f1_score(labels, predictions)
    precision = precision_score(labels, predictions)
    recall = recall_score(labels, predictions)
    cm = confusion_matrix(labels, predictions)

    results = {
        "auc": auc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "confusion_matrix": cm,
        "errors": errors,
        "labels": labels,
        "predictions": predictions,
        "threshold": threshold,
    }

    print("\n=== Evaluation Results ===")
    print(f"  AUC:       {auc:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  Threshold: {threshold:.6f}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\n{classification_report(labels, predictions, target_names=['Normal', 'Anomaly'])}")

    return results


def plot_training_history(history, save_dir="docs"):
    """Plot training and validation loss curves."""
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.plot(history["train_loss"], label="Train Loss", linewidth=2)
    ax.plot(history["val_loss"], label="Val Loss", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("Training History")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "training_history.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved training history plot to {save_dir / 'training_history.png'}")


def plot_error_distribution(errors, labels, threshold, save_dir="docs"):
    """Plot reconstruction error distributions for normal vs anomaly."""
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    normal_errors = errors[labels == 0]
    anomaly_errors = errors[labels == 1]

    ax.hist(normal_errors, bins=50, alpha=0.6, label="Normal", color="steelblue", density=True)
    ax.hist(anomaly_errors, bins=50, alpha=0.6, label="Anomaly", color="coral", density=True)
    ax.axvline(threshold, color="red", linestyle="--", linewidth=2, label=f"Threshold ({threshold:.4f})")
    ax.set_xlabel("Reconstruction Error (MSE)")
    ax.set_ylabel("Density")
    ax.set_title("Reconstruction Error Distribution")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_dir / "error_distribution.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved error distribution plot to {save_dir / 'error_distribution.png'}")


def plot_roc_curve(errors, labels, save_dir="docs"):
    """Plot ROC curve."""
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    fpr, tpr, _ = roc_curve(labels, errors)
    auc = roc_auc_score(labels, errors)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.3)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(save_dir / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved ROC curve to {save_dir / 'roc_curve.png'}")


def plot_spectrogram_comparison(model, test_loader, device, n_samples=3, save_dir="docs"):
    """Plot original vs reconstructed spectrograms for normal and anomaly samples."""
    import torch

    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True)

    model.eval()

    # Gather some samples
    normals = []
    anomalies = []
    with torch.no_grad():
        for batch in test_loader:
            x, y = batch[0].to(device), batch[1]
            x_hat = model(x)
            for i in range(len(x)):
                sample = {
                    "original": x[i].cpu().numpy(),
                    "reconstructed": x_hat[i].cpu().numpy(),
                    "label": y[i].item(),
                }
                if y[i] == 0 and len(normals) < n_samples:
                    normals.append(sample)
                elif y[i] == 1 and len(anomalies) < n_samples:
                    anomalies.append(sample)
                if len(normals) >= n_samples and len(anomalies) >= n_samples:
                    break
            if len(normals) >= n_samples and len(anomalies) >= n_samples:
                break

    # Plot
    samples = normals + anomalies
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(15, 3 * n))

    if n == 1:
        axes = axes[np.newaxis, :]

    for i, s in enumerate(samples):
        label = "Normal" if s["label"] == 0 else "Anomaly"
        diff = np.abs(s["original"] - s["reconstructed"])

        axes[i, 0].imshow(s["original"], aspect="auto", origin="lower", cmap="viridis")
        axes[i, 0].set_title(f"{label} — Original")
        axes[i, 0].set_ylabel("Mel Band")

        axes[i, 1].imshow(s["reconstructed"], aspect="auto", origin="lower", cmap="viridis")
        axes[i, 1].set_title(f"{label} — Reconstructed")

        im = axes[i, 2].imshow(diff, aspect="auto", origin="lower", cmap="hot")
        axes[i, 2].set_title(f"{label} — |Error|")
        plt.colorbar(im, ax=axes[i, 2])

    for ax in axes[-1]:
        ax.set_xlabel("Time Frame")

    fig.suptitle("Spectrogram Reconstruction Comparison", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(save_dir / "spectrogram_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved spectrogram comparison to {save_dir / 'spectrogram_comparison.png'}")


def generate_all_plots(results, history, model, test_loader, device, save_dir="docs"):
    """Generate all evaluation plots."""
    plot_training_history(history, save_dir)

    if results.get("labels") is not None:
        plot_error_distribution(
            results["errors"], results["labels"], results["threshold"], save_dir
        )
        plot_roc_curve(results["errors"], results["labels"], save_dir)
        plot_spectrogram_comparison(model, test_loader, device, save_dir=save_dir)
