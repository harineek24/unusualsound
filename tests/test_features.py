"""Tests for DSP feature extraction."""

import numpy as np
from src.features import (
    extract_mel_spectrogram,
    extract_mfcc,
    extract_fft_magnitude,
    extract_features,
    pad_or_crop,
    normalize_features,
)


def _make_audio(sr=16000, duration=1.0):
    """Generate synthetic audio for testing."""
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # 440 Hz sine wave
    return (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)


def test_mel_spectrogram_shape():
    """Mel spectrogram has correct shape."""
    y = _make_audio(sr=16000, duration=1.0)
    mel = extract_mel_spectrogram(y, sr=16000, n_fft=1024, hop_length=512, n_mels=128)
    assert mel.shape[0] == 128, f"Expected 128 mel bands, got {mel.shape[0]}"
    assert mel.shape[1] > 0, "Expected non-zero time frames"


def test_mfcc_shape():
    """MFCC has correct shape."""
    y = _make_audio()
    mfcc = extract_mfcc(y, sr=16000, n_mfcc=40)
    assert mfcc.shape[0] == 40, f"Expected 40 MFCCs, got {mfcc.shape[0]}"


def test_fft_magnitude_shape():
    """FFT magnitude has correct shape."""
    y = _make_audio()
    fft = extract_fft_magnitude(y, n_fft=1024, hop_length=512)
    assert fft.shape[0] == 513, f"Expected 513 bins, got {fft.shape[0]}"


def test_extract_features_dispatch():
    """extract_features dispatches to correct extractor."""
    y = _make_audio()
    mel = extract_features(y, feature_type="mel_spectrogram", n_fft=1024, hop_length=512, n_mels=128)
    assert mel.shape[0] == 128

    mfcc = extract_features(y, feature_type="mfcc", n_fft=1024, hop_length=512, n_mfcc=40)
    assert mfcc.shape[0] == 40


def test_pad_or_crop_pad():
    """Padding extends short features."""
    feat = np.random.randn(128, 10)
    out = pad_or_crop(feat, max_frames=20)
    assert out.shape == (128, 20)
    # Padded region should be zeros
    assert np.allclose(out[:, 10:], 0)


def test_pad_or_crop_crop():
    """Cropping truncates long features."""
    feat = np.random.randn(128, 50)
    out = pad_or_crop(feat, max_frames=20)
    assert out.shape == (128, 20)
    assert np.allclose(out, feat[:, :20])


def test_normalize_features():
    """Normalization produces ~zero mean, ~unit std."""
    features = np.random.randn(100, 128, 50).astype(np.float32)
    normed, mean, std = normalize_features(features)
    # Check shape preserved
    assert normed.shape == features.shape
    # Mean should be close to 0
    assert abs(normed.mean()) < 0.1
