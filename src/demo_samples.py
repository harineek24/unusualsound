"""
Generate synthetic audio samples that mimic industrial machine sounds.

Used for the Streamlit demo so the app works out-of-the-box without
downloading the full MIMII dataset. Creates realistic-sounding "normal"
(steady machine hum) and "anomaly" (hum + irregular transients) samples.
"""

import numpy as np
import soundfile as sf
from pathlib import Path


def generate_machine_hum(
    sr: int = 16000,
    duration: float = 10.0,
    fundamental: float = 120.0,
    n_harmonics: int = 6,
    noise_level: float = 0.05,
    seed: int = None,
) -> np.ndarray:
    """Generate a steady machine hum (normal operating sound).

    Simulates a rotating machine with a fundamental frequency and harmonics,
    plus low-level broadband noise from bearings/airflow.
    """
    if seed is not None:
        np.random.seed(seed)

    n_samples = int(sr * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False)

    signal = np.zeros(n_samples)

    # Fundamental + harmonics (amplitude decreases with harmonic number)
    for h in range(1, n_harmonics + 1):
        amplitude = 0.3 / h
        # Slight frequency wobble for realism
        freq_mod = fundamental * h + 0.5 * np.sin(2 * np.pi * 0.1 * t)
        phase = np.cumsum(2 * np.pi * freq_mod / sr)
        signal += amplitude * np.sin(phase)

    # Broadband noise (bearing / airflow)
    signal += noise_level * np.random.randn(n_samples)

    # Gentle amplitude modulation (RPM fluctuation)
    am = 1.0 + 0.05 * np.sin(2 * np.pi * 0.3 * t)
    signal *= am

    # Normalize
    signal = signal / np.max(np.abs(signal)) * 0.7
    return signal.astype(np.float32)


def generate_anomaly_sound(
    sr: int = 16000,
    duration: float = 10.0,
    fundamental: float = 120.0,
    anomaly_type: str = "clicks",
    seed: int = None,
) -> np.ndarray:
    """Generate abnormal machine sound (base hum + anomaly artifacts).

    Anomaly types:
    - 'clicks': Periodic metallic clicks (bearing damage)
    - 'rattle': Broadband bursts (loose component)
    - 'imbalance': Strong amplitude modulation (rotor imbalance)
    - 'friction': High-frequency squealing (friction/wear)
    """
    if seed is not None:
        np.random.seed(seed)

    # Start with normal hum
    signal = generate_machine_hum(sr=sr, duration=duration, fundamental=fundamental)

    n_samples = int(sr * duration)
    t = np.linspace(0, duration, n_samples, endpoint=False)

    if anomaly_type == "clicks":
        # Periodic sharp clicks — like a damaged bearing inner race
        click_rate = 7.3  # Hz (once per rotation roughly)
        click_times = np.arange(0, duration, 1.0 / click_rate)
        for ct in click_times:
            idx = int(ct * sr)
            if idx + 80 < n_samples:
                # Short, sharp transient
                click = 0.4 * np.exp(-np.linspace(0, 10, 80)) * np.sin(
                    2 * np.pi * 3500 * np.linspace(0, 80 / sr, 80)
                )
                # Slight randomness in amplitude
                click *= (0.7 + 0.6 * np.random.rand())
                signal[idx:idx + 80] += click

    elif anomaly_type == "rattle":
        # Broadband noise bursts — loose component vibrating
        burst_times = np.random.uniform(0, duration, size=15)
        for bt in burst_times:
            idx = int(bt * sr)
            burst_len = int(sr * np.random.uniform(0.05, 0.2))
            if idx + burst_len < n_samples:
                burst = 0.3 * np.random.randn(burst_len)
                envelope = np.hanning(burst_len)
                signal[idx:idx + burst_len] += burst * envelope

    elif anomaly_type == "imbalance":
        # Strong sinusoidal amplitude modulation — rotor imbalance
        mod_freq = fundamental / 60  # once per revolution at low speed
        modulation = 1.0 + 0.5 * np.sin(2 * np.pi * mod_freq * t)
        signal *= modulation
        # Extra sub-harmonic
        signal += 0.15 * np.sin(2 * np.pi * fundamental * 0.5 * t)

    elif anomaly_type == "friction":
        # High-frequency squealing
        squeal_freq = 4200.0
        squeal = 0.2 * np.sin(2 * np.pi * squeal_freq * t)
        # Intermittent — on/off pattern
        gate = (np.sin(2 * np.pi * 0.8 * t) > 0.3).astype(np.float32)
        # Smooth the gate
        from scipy.ndimage import uniform_filter1d
        gate = uniform_filter1d(gate.astype(float), size=int(sr * 0.02))
        signal += squeal * gate

    # Normalize
    signal = signal / np.max(np.abs(signal)) * 0.7
    return signal.astype(np.float32)


SAMPLE_CATALOG = [
    {"name": "Normal Fan (steady)", "type": "normal", "fundamental": 120.0, "seed": 42},
    {"name": "Normal Fan (higher RPM)", "type": "normal", "fundamental": 180.0, "seed": 99},
    {"name": "Anomaly: Bearing Clicks", "type": "anomaly", "anomaly_type": "clicks", "seed": 7},
    {"name": "Anomaly: Loose Rattle", "type": "anomaly", "anomaly_type": "rattle", "seed": 13},
    {"name": "Anomaly: Rotor Imbalance", "type": "anomaly", "anomaly_type": "imbalance", "seed": 21},
    {"name": "Anomaly: Friction Squeal", "type": "anomaly", "anomaly_type": "friction", "seed": 33},
]


def generate_sample(sample_info: dict, sr: int = 16000, duration: float = 10.0) -> np.ndarray:
    """Generate audio from a sample catalog entry."""
    if sample_info["type"] == "normal":
        return generate_machine_hum(
            sr=sr, duration=duration,
            fundamental=sample_info.get("fundamental", 120.0),
            seed=sample_info.get("seed"),
        )
    else:
        return generate_anomaly_sound(
            sr=sr, duration=duration,
            fundamental=sample_info.get("fundamental", 120.0),
            anomaly_type=sample_info.get("anomaly_type", "clicks"),
            seed=sample_info.get("seed"),
        )


def save_sample_wav(audio: np.ndarray, path: str, sr: int = 16000):
    """Save audio array to WAV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, sr)


def generate_all_samples(output_dir: str = "data/samples", sr: int = 16000, duration: float = 10.0):
    """Generate all demo samples and save as WAV files.

    Returns:
        List of dicts with sample info and file paths.
    """
    output_dir = Path(output_dir)
    results = []

    for i, info in enumerate(SAMPLE_CATALOG):
        audio = generate_sample(info, sr=sr, duration=duration)
        filename = f"{info['type']}_{i:02d}_{info['name'].lower().replace(' ', '_').replace(':', '').replace('(', '').replace(')', '')}.wav"
        filepath = output_dir / filename
        save_sample_wav(audio, filepath, sr=sr)
        results.append({**info, "path": str(filepath)})
        print(f"  Generated: {filepath}")

    return results


if __name__ == "__main__":
    print("Generating demo samples...")
    samples = generate_all_samples()
    print(f"\nGenerated {len(samples)} samples.")
