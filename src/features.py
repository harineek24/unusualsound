"""
DSP and feature extraction pipeline.

Converts raw audio waveforms into spectral features suitable for
the autoencoder model: Mel spectrograms, MFCCs, or raw FFT magnitudes.
"""

import numpy as np
import librosa


def extract_mel_spectrogram(
    y: np.ndarray,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 128,
    power: float = 2.0,
) -> np.ndarray:
    """Compute log-Mel spectrogram from audio waveform.

    Args:
        y: 1D audio signal.
        sr: Sample rate.
        n_fft: FFT window size.
        hop_length: Hop between frames.
        n_mels: Number of Mel bands.
        power: Exponent for magnitude spectrogram.

    Returns:
        Log-Mel spectrogram of shape (n_mels, T).
    """
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length,
        n_mels=n_mels, power=power,
    )
    # Convert to log scale (dB), clamp floor to avoid log(0)
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel


def extract_mfcc(
    y: np.ndarray,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mfcc: int = 40,
) -> np.ndarray:
    """Compute MFCCs from audio waveform.

    Returns:
        MFCC array of shape (n_mfcc, T).
    """
    mfcc = librosa.feature.mfcc(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mfcc=n_mfcc,
    )
    return mfcc


def extract_fft_magnitude(
    y: np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 512,
) -> np.ndarray:
    """Compute STFT magnitude spectrogram.

    Returns:
        Magnitude spectrogram of shape (n_fft//2 + 1, T).
    """
    stft = librosa.stft(y, n_fft=n_fft, hop_length=hop_length)
    magnitude = np.abs(stft)
    # Log scale
    log_mag = librosa.amplitude_to_db(magnitude, ref=np.max)
    return log_mag


def extract_features(
    y: np.ndarray,
    sr: int = 16000,
    feature_type: str = "mel_spectrogram",
    **kwargs,
) -> np.ndarray:
    """Dispatch to the appropriate feature extractor.

    Args:
        y: 1D audio.
        sr: Sample rate.
        feature_type: One of 'mel_spectrogram', 'mfcc', 'fft'.

    Returns:
        2D feature array of shape (feature_dim, T).
    """
    if feature_type == "mel_spectrogram":
        return extract_mel_spectrogram(y, sr=sr, **kwargs)
    elif feature_type == "mfcc":
        return extract_mfcc(y, sr=sr, **kwargs)
    elif feature_type == "fft":
        return extract_fft_magnitude(y, **kwargs)
    else:
        raise ValueError(f"Unknown feature type: {feature_type}")


def pad_or_crop(feature: np.ndarray, max_frames: int) -> np.ndarray:
    """Pad or crop a feature array to a fixed number of time frames.

    Args:
        feature: Array of shape (feature_dim, T).
        max_frames: Target number of frames.

    Returns:
        Array of shape (feature_dim, max_frames).
    """
    _, t = feature.shape
    if t >= max_frames:
        return feature[:, :max_frames]
    else:
        pad_width = max_frames - t
        return np.pad(feature, ((0, 0), (0, pad_width)), mode="constant", constant_values=0)


def process_file_list(
    file_list: list,
    sr: int = 16000,
    duration: float = 10.0,
    feature_type: str = "mel_spectrogram",
    max_frames: int = 313,
    **feature_kwargs,
) -> np.ndarray:
    """Extract features from a list of audio files.

    Args:
        file_list: List of .wav file paths.
        sr: Sample rate.
        duration: Max clip duration.
        feature_type: Feature extraction method.
        max_frames: Fixed number of time frames per sample.

    Returns:
        Array of shape (N, feature_dim, max_frames).
    """
    from tqdm import tqdm
    from src.dataset import load_audio

    features = []
    for fp in tqdm(file_list, desc=f"Extracting {feature_type}"):
        y = load_audio(fp, sr=sr, duration=duration)
        feat = extract_features(y, sr=sr, feature_type=feature_type, **feature_kwargs)
        feat = pad_or_crop(feat, max_frames)
        features.append(feat)

    return np.stack(features, axis=0)


def normalize_features(
    features: np.ndarray,
    mean: np.ndarray = None,
    std: np.ndarray = None,
):
    """Per-feature-dimension z-score normalization.

    Args:
        features: Array of shape (N, feature_dim, T).
        mean: Precomputed mean (shape: feature_dim, 1). If None, computed from data.
        std: Precomputed std. If None, computed from data.

    Returns:
        Tuple of (normalized_features, mean, std).
    """
    if mean is None:
        # Compute over samples and time, keep feature_dim
        mean = features.mean(axis=(0, 2), keepdims=True)  # (1, feature_dim, 1)
        std = features.std(axis=(0, 2), keepdims=True) + 1e-8

    normalized = (features - mean) / std
    return normalized, mean, std
