"""
MIMII dataset download, loading, and preprocessing utilities.

The MIMII dataset contains sounds from industrial machines (fans, pumps, sliders,
valves) recorded under normal and anomalous operating conditions.
Reference: https://zenodo.org/record/3384388
"""

import os
import glob
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import librosa
import torch
from torch.utils.data import Dataset, DataLoader

# MIMII Zenodo download URLs per machine type
MIMII_URLS = {
    "fan": "https://zenodo.org/record/3384388/files/dev_data_fan.zip",
    "pump": "https://zenodo.org/record/3384388/files/dev_data_pump.zip",
    "slider": "https://zenodo.org/record/3384388/files/dev_data_slider.zip",
    "valve": "https://zenodo.org/record/3384388/files/dev_data_valve.zip",
}


def download_mimii(machine_type: str, data_dir: str = "data") -> Path:
    """Download and extract MIMII dataset for a given machine type.

    Args:
        machine_type: One of 'fan', 'pump', 'slider', 'valve'.
        data_dir: Root directory to store data.

    Returns:
        Path to extracted dataset directory.
    """
    if machine_type not in MIMII_URLS:
        raise ValueError(f"Unknown machine type: {machine_type}. Choose from {list(MIMII_URLS.keys())}")

    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    zip_path = data_dir / f"dev_data_{machine_type}.zip"
    extract_dir = data_dir / f"dev_data_{machine_type}"

    if extract_dir.exists():
        print(f"Dataset already exists at {extract_dir}")
        return extract_dir

    url = MIMII_URLS[machine_type]
    print(f"Downloading {machine_type} dataset from {url}...")
    urllib.request.urlretrieve(url, zip_path, _download_progress)
    print("\nDownload complete.")

    print(f"Extracting to {extract_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(data_dir)
    print("Extraction complete.")

    # Clean up zip
    zip_path.unlink()
    return extract_dir


def _download_progress(block_num, block_size, total_size):
    """Progress callback for urllib.request.urlretrieve."""
    downloaded = block_num * block_size
    if total_size > 0:
        pct = min(100, downloaded * 100 / total_size)
        print(f"\r  {pct:.1f}% ({downloaded / 1e6:.1f} MB / {total_size / 1e6:.1f} MB)", end="")


def find_audio_files(data_dir: str, machine_type: str, machine_id: str = "id_00"):
    """Locate normal and anomaly .wav files in the MIMII directory structure.

    Expected structure:
        data_dir/fan/id_00/normal/*.wav
        data_dir/fan/id_00/abnormal/*.wav  (MIMII uses 'abnormal' not 'anomaly')

    Returns:
        dict with keys 'normal' and 'anomaly', each a list of file paths.
    """
    base = Path(data_dir)

    # MIMII structure after extraction: dev_data_<type>/<type>/<id>/normal|abnormal
    # Try multiple possible structures
    search_paths = [
        base / machine_type / machine_id,
        base / f"dev_data_{machine_type}" / machine_type / machine_id,
        base / f"{machine_type}" / machine_id,
    ]

    audio_dir = None
    for p in search_paths:
        if p.exists():
            audio_dir = p
            break

    if audio_dir is None:
        raise FileNotFoundError(
            f"Could not find audio directory. Searched: {[str(p) for p in search_paths]}"
        )

    normal_files = sorted(glob.glob(str(audio_dir / "normal" / "*.wav")))
    anomaly_files = sorted(glob.glob(str(audio_dir / "abnormal" / "*.wav")))

    # Some MIMII versions use 'anomaly' instead of 'abnormal'
    if not anomaly_files:
        anomaly_files = sorted(glob.glob(str(audio_dir / "anomaly" / "*.wav")))

    print(f"Found {len(normal_files)} normal, {len(anomaly_files)} anomaly files in {audio_dir}")
    return {"normal": normal_files, "anomaly": anomaly_files}


def load_audio(file_path: str, sr: int = 16000, duration: float = None) -> np.ndarray:
    """Load a single audio file.

    Args:
        file_path: Path to .wav file.
        sr: Target sample rate.
        duration: Max duration in seconds (None = full clip).

    Returns:
        1D numpy array of audio samples.
    """
    y, _ = librosa.load(file_path, sr=sr, duration=duration, mono=True)
    return y


class MIMIIDataset(Dataset):
    """PyTorch Dataset for MIMII audio features.

    Loads precomputed feature arrays (e.g., Mel spectrograms) for training
    or evaluation.
    """

    def __init__(self, features: np.ndarray, labels: np.ndarray = None):
        """
        Args:
            features: Array of shape (N, n_mels, T) or (N, feature_dim).
            labels: Optional array of shape (N,) with 0=normal, 1=anomaly.
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels) if labels is not None else None

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        x = self.features[idx]
        if self.labels is not None:
            return x, self.labels[idx]
        return x


def create_dataloaders(
    normal_features: np.ndarray,
    anomaly_features: np.ndarray = None,
    val_split: float = 0.1,
    batch_size: int = 32,
    seed: int = 42,
):
    """Create train/val/test DataLoaders.

    Training uses only normal data (unsupervised).
    Test set includes both normal and anomaly data.

    Returns:
        dict with 'train', 'val', and optionally 'test' DataLoaders.
    """
    rng = np.random.RandomState(seed)

    # Shuffle normal data
    n = len(normal_features)
    indices = rng.permutation(n)
    val_size = int(n * val_split)

    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    train_features = normal_features[train_idx]
    val_features = normal_features[val_idx]

    train_ds = MIMIIDataset(train_features)
    val_ds = MIMIIDataset(val_features)

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False),
    }

    # Test set: normal (label=0) + anomaly (label=1)
    if anomaly_features is not None and len(anomaly_features) > 0:
        test_features = np.concatenate([val_features, anomaly_features], axis=0)
        test_labels = np.concatenate([
            np.zeros(len(val_features)),
            np.ones(len(anomaly_features)),
        ])
        test_ds = MIMIIDataset(test_features, test_labels)
        loaders["test"] = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return loaders
