# Edge Anomaly Detection for Predictive Maintenance

An end-to-end anomaly detection system for industrial equipment — from raw audio signal processing to edge-optimized model deployment. Built for detecting abnormal machine sounds in real-time on resource-constrained microcontrollers.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/harineek24/unusualsound/blob/main/notebooks/anomaly_detection_demo.ipynb)

**[Try the Interactive Demo →](#interactive-demo)** Upload audio, see spectrograms live, and watch the model score anomalies in real time.

## Problem Statement

Factory equipment fails unexpectedly, causing costly downtime. Early detection of abnormal sounds enables predictive maintenance. Cloud-based solutions face latency, connectivity, and cost issues when streaming audio from thousands of sensors — on-device inference solves this.

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│  Raw Audio   │────▶│  DSP Pipeline │────▶│  Autoencoder │────▶│   Anomaly    │
│  (16kHz wav) │     │  (Mel Spec)   │     │  (Conv1D)    │     │  Detection   │
└─────────────┘     └──────────────┘     └──────────────┘     └──────────────┘
                          │                      │                     │
                     FFT + Mel          Reconstruction          Error > Threshold
                     Filterbank            Error                  = Anomaly
```

### DSP Pipeline

```
Raw Waveform ──▶ STFT (n_fft=1024) ──▶ Mel Filterbank (128 bands) ──▶ Log Scale ──▶ Normalize
     │                  │                        │                          │
  16kHz mono      Frequency domain        Perceptual scale          dB spectrogram
  10s clips       512 hop length          Compressed features       (128 x 313)
```

### Model Architecture (Conv1D Autoencoder)

```
Input (128, 313)
    │
    ▼
┌─────────────────────────┐
│  Encoder                │
│  Conv1D(128→64, k=7)   │
│  BatchNorm + ReLU       │
│  Conv1D(64→32, k=7)    │
│  BatchNorm + ReLU       │
│  AdaptiveAvgPool1d(1)   │
│  Linear(32→32)          │──── Latent Space (32-dim)
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│  Decoder                │
│  Linear(32→32)          │
│  Expand to (32, 313)    │
│  Conv1D(32→64, k=7)    │
│  BatchNorm + ReLU       │
│  Conv1D(64→128, k=7)   │
└─────────────────────────┘
    │
    ▼
Output (128, 313)
```

### Detection Logic

```
                    ┌──────────┐
Normal Sound ──────▶│          │──────▶ Low Error  ──▶ ✓ Normal
                    │ Trained  │
                    │ Auto-    │
                    │ encoder  │
Anomaly Sound ─────▶│          │──────▶ High Error ──▶ ✗ Anomaly
                    └──────────┘
                         │
              Threshold = 95th percentile
              of training reconstruction errors
```

## Project Structure

```
unusualsound/
├── streamlit_app.py          # Interactive web demo (Streamlit)
├── configs/
│   └── default.yaml          # All hyperparameters and settings
├── src/
│   ├── dataset.py            # MIMII download, loading, PyTorch Dataset
│   ├── features.py           # DSP: Mel spectrograms, MFCC, FFT
│   ├── model.py              # Dense & Conv1D autoencoder architectures
│   ├── train.py              # Training loop with early stopping
│   ├── evaluate.py           # Metrics (AUC, F1) and visualization
│   ├── convert.py            # ONNX and TFLite export + quantization
│   ├── edge.py               # Inference profiling and memory budgeting
│   └── demo_samples.py       # Synthetic audio generator for demo
├── .streamlit/
│   └── config.toml           # Streamlit theme and server config
├── notebooks/
│   └── anomaly_detection_demo.ipynb  # One-click Colab demo
├── tests/
│   ├── test_model.py         # Model architecture tests
│   └── test_features.py      # DSP feature extraction tests
├── models/                   # Saved models (.pth, .onnx, .tflite)
├── data/                     # Downloaded datasets (gitignored)
├── docs/                     # Generated plots and diagrams
├── run_pipeline.py           # End-to-end pipeline script
├── requirements.txt          # Streamlit Cloud / lightweight deps
├── requirements-full.txt     # Full pipeline deps (training, TFLite export)
├── requirements-streamlit.txt # Alias of requirements.txt
└── README.md
```

## Interactive Demo

### Option 1: Streamlit App (Recommended)

Run the interactive web app locally — works immediately, no training required:

```bash
git clone https://github.com/harineek24/unusualsound.git
cd unusualsound
pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app lets you:
- **Upload audio** or pick from built-in synthetic machine samples
- **See the spectrogram** generated in real time
- **Watch the model score** each sample as normal or anomaly
- **Toggle between PyTorch and ONNX** inference backends
- **Inspect the edge deployment** memory budget for Cortex-M4

> The app works in **demo mode** out of the box with an untrained model and synthetic samples.
> Train a real model with `python run_pipeline.py` for accurate anomaly detection.

#### Deploy to Streamlit Community Cloud (Free)

1. Fork this repo to your GitHub account
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Create a new app pointing to `streamlit_app.py`
4. Deploy — `requirements.txt` is auto-detected by Streamlit Cloud

### Option 2: Google Colab

Click the "Open in Colab" badge above — everything runs in the browser with free GPU.

### Option 3: Full Pipeline (Local)

```bash
git clone https://github.com/harineek24/unusualsound.git
cd unusualsound
pip install -r requirements-full.txt

# Run full pipeline (downloads data, trains, evaluates, converts, profiles)
python run_pipeline.py --config configs/default.yaml

# Then launch the Streamlit app with the trained model
streamlit run streamlit_app.py
```

## Dataset

**MIMII (Malfunctioning Industrial Machine Investigation and Inspection)**
- Source: [Zenodo](https://zenodo.org/record/3384388)
- Machine types: fans, pumps, sliders, valves
- Format: 16kHz mono WAV, ~10s clips
- Labels: normal / abnormal operating conditions
- Used for: DCASE Challenge on machine sound anomaly detection

## Key Technical Details

### Signal Processing

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Sample rate | 16 kHz | Standard for machine audio |
| FFT size | 1024 | ~64ms window at 16kHz |
| Hop length | 512 | 50% overlap |
| Mel bands | 128 | Good frequency resolution |
| Feature shape | (128, 313) | Per 10s clip |

### Model Specifications

| Property | Value |
|----------|-------|
| Architecture | 1D-Conv Autoencoder |
| Latent dimension | 32 |
| Kernel size | 7 |
| Training data | Normal samples only |
| Loss function | MSE reconstruction |
| Anomaly criterion | Reconstruction error > threshold |

### Edge Deployment

| Metric | Value |
|--------|-------|
| Target device | ARM Cortex-M4 |
| Flash budget | 256 KB |
| RAM budget | 64 KB |
| Export formats | ONNX, TFLite (int8) |
| Quantization | Post-training int8 |

### Why These Choices?

- **Autoencoder over classifier**: In real industrial settings, failure data is scarce. Autoencoders only need normal data — a one-class approach that's more realistic for deployment.
- **Conv1D over Conv2D**: Operating on the time axis of spectrograms is sufficient and keeps the model small.
- **Int8 quantization**: 4x size reduction with ~1-2% accuracy loss — worth it for fitting in MCU flash.
- **On-device over cloud**: Sub-second latency, no WiFi dependency, lower cost at scale.

## Model Conversion Pipeline

```
PyTorch (.pth)
    │
    ├──▶ ONNX (.onnx)          Cross-platform, ONNX Runtime
    │       │
    │       └──▶ Validate against PyTorch outputs
    │
    └──▶ TFLite (.tflite)      Via ONNX → TF SavedModel → TFLite
            │
            └──▶ Int8 quantization with representative dataset calibration
```

## Running Tests

```bash
# Requires: pip install pytest
pytest tests/ -v
```

## Next Steps

With actual hardware, the next steps would be:
- Deploy using TF Lite Micro on a Cortex-M4 dev board
- Add real-time audio capture loop via I2S microphone
- Test with live sensor data from industrial equipment
- Explore pruning and knowledge distillation for further size reduction
- Add continuous learning for adapting to equipment aging

## References

- [MIMII Dataset](https://zenodo.org/record/3384388) — Harsh Purohit et al., DCASE 2019
- [TFLite Micro](https://www.tensorflow.org/lite/microcontrollers) — TensorFlow Lite for Microcontrollers
- [librosa](https://librosa.org/) — Audio and music signal analysis in Python
- [ONNX](https://onnx.ai/) — Open Neural Network Exchange
