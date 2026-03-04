"""
Streamlit interactive demo for Edge Anomaly Detection.

Features:
- Upload an audio file or pick from built-in synthetic samples
- Visualize waveform and Mel spectrogram in real time
- Run anomaly detection and see the reconstruction error score
- Toggle between PyTorch (float32) and ONNX inference
- Inspect model architecture and edge deployment memory budget
"""

import io
import os
import time
from pathlib import Path

import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
import torch
import yaml

matplotlib.use("Agg")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Edge Anomaly Detection",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Constants ────────────────────────────────────────────────────────────────
CONFIG_PATH = "configs/default.yaml"
MODEL_PTH_PATH = "models/autoencoder.pth"
MODEL_ONNX_PATH = "models/autoencoder.onnx"
DEFAULT_SR = 16000
DEFAULT_DURATION = 10.0


# ── Helpers ──────────────────────────────────────────────────────────────────
@st.cache_resource
def load_config():
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


@st.cache_resource
def load_pytorch_model(config):
    """Load trained PyTorch model from checkpoint, or create a fresh one for demo."""
    from src.model import build_model, count_parameters

    if os.path.exists(MODEL_PTH_PATH):
        checkpoint = torch.load(MODEL_PTH_PATH, map_location="cpu", weights_only=False)
        model = build_model(checkpoint.get("config", config))
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        threshold = checkpoint.get("threshold", 0.5)
        norm_mean = checkpoint.get("norm_mean")
        norm_std = checkpoint.get("norm_std")
        param_info = checkpoint.get("param_info", count_parameters(model))
        trained = True
    else:
        # Demo mode: untrained model — uses random weights
        model = build_model(config)
        model.eval()
        threshold = 0.5  # placeholder
        norm_mean = None
        norm_std = None
        param_info = count_parameters(model)
        trained = False

    return model, threshold, norm_mean, norm_std, param_info, trained


@st.cache_resource
def load_onnx_session():
    """Load ONNX Runtime session if model exists."""
    if not os.path.exists(MODEL_ONNX_PATH):
        return None
    import onnxruntime as ort
    return ort.InferenceSession(MODEL_ONNX_PATH, providers=["CPUExecutionProvider"])


def extract_features(audio, sr, config):
    """Extract Mel spectrogram from audio array."""
    from src.features import extract_mel_spectrogram, pad_or_crop

    feat_cfg = config["features"]
    mel = extract_mel_spectrogram(
        audio, sr=sr,
        n_fft=feat_cfg["n_fft"],
        hop_length=feat_cfg["hop_length"],
        n_mels=feat_cfg["n_mels"],
    )
    mel = pad_or_crop(mel, feat_cfg["max_frames"])
    return mel


def normalize(features, mean, std):
    """Apply z-score normalization."""
    if mean is not None and std is not None:
        # mean/std shape: (1, 128, 1) — squeeze batch dim only to get (128, 1)
        m = mean.squeeze(0) if mean.ndim == 3 else mean
        s = std.squeeze(0) if std.ndim == 3 else std
        return (features - m) / (s + 1e-8)
    # If no stats, do per-sample normalization
    m = features.mean()
    s = features.std() + 1e-8
    return (features - m) / s


def run_pytorch_inference(model, features_tensor):
    """Run inference with PyTorch model. Returns reconstruction and time."""
    model.eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        reconstruction = model(features_tensor)
        elapsed = (time.perf_counter() - t0) * 1000
    return reconstruction, elapsed


def run_onnx_inference(session, features_np):
    """Run inference with ONNX Runtime. Returns reconstruction and time."""
    t0 = time.perf_counter()
    result = session.run(None, {"input": features_np})[0]
    elapsed = (time.perf_counter() - t0) * 1000
    return result, elapsed


def compute_anomaly_score(original, reconstruction):
    """Compute MSE reconstruction error."""
    return float(np.mean((original - reconstruction) ** 2))


def plot_waveform(audio, sr, title="Waveform"):
    """Plot audio waveform."""
    fig, ax = plt.subplots(figsize=(10, 2.5))
    t = np.arange(len(audio)) / sr
    ax.plot(t, audio, linewidth=0.4, color="#4A90D9")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.set_xlim(0, t[-1])
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return fig


def plot_spectrogram(mel, sr, hop_length, title="Mel Spectrogram"):
    """Plot Mel spectrogram."""
    fig, ax = plt.subplots(figsize=(10, 3.5))
    im = ax.imshow(
        mel, aspect="auto", origin="lower", cmap="viridis",
        extent=[0, mel.shape[1] * hop_length / sr, 0, mel.shape[0]],
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mel Band")
    ax.set_title(title)
    plt.colorbar(im, ax=ax, label="dB")
    fig.tight_layout()
    return fig


def plot_reconstruction_comparison(original, reconstructed, hop_length, sr):
    """Side-by-side original, reconstruction, and error map."""
    error = np.abs(original - reconstructed)
    t_extent = original.shape[1] * hop_length / sr

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))

    im0 = axes[0].imshow(original, aspect="auto", origin="lower", cmap="viridis",
                          extent=[0, t_extent, 0, original.shape[0]])
    axes[0].set_title("Original")
    axes[0].set_ylabel("Mel Band")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(reconstructed, aspect="auto", origin="lower", cmap="viridis",
                          extent=[0, t_extent, 0, original.shape[0]])
    axes[1].set_title("Reconstructed")
    plt.colorbar(im1, ax=axes[1])

    im2 = axes[2].imshow(error, aspect="auto", origin="lower", cmap="hot",
                          extent=[0, t_extent, 0, original.shape[0]])
    axes[2].set_title("|Reconstruction Error|")
    plt.colorbar(im2, ax=axes[2])

    for ax in axes:
        ax.set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def plot_score_gauge(score, threshold, trained):
    """Render a visual gauge of the anomaly score vs threshold."""
    fig, ax = plt.subplots(figsize=(8, 1.5))

    # Score bar
    max_val = max(score * 2, threshold * 2, 1.0)
    bar_color = "#E74C3C" if score > threshold else "#2ECC71"
    ax.barh(0, score, height=0.5, color=bar_color, alpha=0.85, zorder=2)

    # Threshold line
    ax.axvline(threshold, color="#E67E22", linewidth=2.5, linestyle="--", zorder=3,
               label=f"Threshold: {threshold:.4f}")

    ax.set_xlim(0, max_val)
    ax.set_yticks([])
    ax.set_xlabel("Reconstruction Error (MSE)")

    label = "ANOMALY" if score > threshold else "NORMAL"
    ax.set_title(f"Score: {score:.6f}  |  Verdict: {label}", fontweight="bold",
                 color=bar_color)
    if not trained:
        ax.set_title(f"Score: {score:.6f}  |  Demo mode (untrained model)", fontweight="bold",
                     color="#888888")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.2, axis="x")
    fig.tight_layout()
    return fig


# ── Sidebar ──────────────────────────────────────────────────────────────────
def render_sidebar(config, param_info, trained):
    st.sidebar.title("Configuration")

    if trained:
        st.sidebar.success("Trained model loaded")
    else:
        st.sidebar.warning("Demo mode — untrained model\n\nRun `python run_pipeline.py` to train")

    st.sidebar.markdown("---")

    # Model info
    st.sidebar.subheader("Model")
    st.sidebar.text(f"Type: {config['model']['type']}")
    st.sidebar.text(f"Parameters: {param_info['total_params']:,}")
    st.sidebar.text(f"Size (f32): {param_info['size_kb']:.1f} KB")
    st.sidebar.text(f"Latent dim: {config['model']['latent_dim']}")

    st.sidebar.markdown("---")

    # DSP info
    st.sidebar.subheader("DSP Settings")
    st.sidebar.text(f"Sample rate: {config['data']['sample_rate']} Hz")
    st.sidebar.text(f"FFT size: {config['features']['n_fft']}")
    st.sidebar.text(f"Hop length: {config['features']['hop_length']}")
    st.sidebar.text(f"Mel bands: {config['features']['n_mels']}")
    st.sidebar.text(f"Feature shape: ({config['features']['n_mels']}, {config['features']['max_frames']})")

    st.sidebar.markdown("---")

    # Inference backend
    onnx_available = os.path.exists(MODEL_ONNX_PATH)
    backend_options = ["PyTorch (float32)"]
    if onnx_available:
        backend_options.append("ONNX Runtime")
    backend = st.sidebar.radio("Inference Backend", backend_options)

    st.sidebar.markdown("---")

    # Edge target
    st.sidebar.subheader("Edge Target")
    st.sidebar.text(f"Device: {config['edge']['target_device']}")
    st.sidebar.text(f"Flash: {config['edge']['flash_size_kb']} KB")
    st.sidebar.text(f"RAM: {config['edge']['ram_size_kb']} KB")

    return backend


# ── How It Works — Learning Guide ─────────────────────────────────────────
def render_learning_guide(config, param_info):
    """Render the full educational walkthrough as an expandable section."""
    st.markdown("---")
    st.subheader("How It Works — A Complete Guide")
    st.markdown(
        "New to ML or audio processing? Open any section below to learn "
        "what each part of this project does and why."
    )

    # ── 1. The Problem ───────────────────────────────────────────────
    with st.expander("1. The Problem: Why Detect Anomalies in Sound?"):
        st.markdown("""
Factories have machines — fans, pumps, motors — running 24/7. When a bearing
starts to fail or a component comes loose, the machine's **sound changes**
before it fully breaks down. If you catch that change early, you avoid
expensive breakdowns and unplanned downtime.

**The goal:** put a tiny, cheap microphone + processor **on the machine itself**
(this is what "edge" means) that listens constantly and flags when something
sounds wrong — no cloud connection needed.

**Why sound?** Because microphones are cheap ($0.50), non-invasive (no need to
open the machine), and sound carries a surprising amount of diagnostic
information. A trained mechanic can hear bearing wear — this project teaches
a neural network to do the same thing.
        """)

    # ── 2. How Machines Sound ────────────────────────────────────────
    with st.expander("2. How Machines Sound (The Data)"):
        st.markdown("""
#### Normal sounds

A healthy fan produces a **steady hum**. Physically, this comes from:

- A **fundamental frequency** (say 120 Hz) — set by the rotation speed
- **Harmonics** (240 Hz, 360 Hz, 480 Hz, ...) — integer multiples that get
  quieter as they go higher. These come from the blade geometry
- **Broadband noise** — a quiet hiss from turbulent airflow and bearing friction

The result is a stable, predictable sound signature.

#### Anomaly sounds

When something goes wrong, **new sound components appear** on top of the
normal hum:

| Fault | What it sounds like | Physical cause |
|---|---|---|
| **Bearing clicks** | Sharp metallic ticks at a regular rate | Damaged inner race — each ball hits the defect once per revolution |
| **Rattle** | Random broadband bursts | A loose screw or shield vibrating intermittently |
| **Rotor imbalance** | Volume wobbles up and down rhythmically | Bent shaft or uneven mass — one side is heavier |
| **Friction squeal** | High-pitched whine that comes and goes | Parts rubbing that shouldn't be — worn seal or misalignment |

#### In this project

Since we don't have real factory recordings, `demo_samples.py` **synthesizes**
these mathematically using sine waves, noise, and envelopes. The patterns
closely mimic real MIMII dataset recordings, which is a public dataset of
real factory machine sounds from Hitachi.
        """)

    # ── 3. Feature Extraction ────────────────────────────────────────
    with st.expander("3. Turning Sound into Numbers (Feature Extraction)"):
        st.markdown(f"""
Raw audio is just a list of amplitude values sampled **{config['data']['sample_rate']:,}
times per second**. A 10-second clip = 160,000 numbers. That's way too much raw
data for a tiny model to process directly, and most of it is redundant.

We need a smarter representation. Enter the **Mel spectrogram**.

---

#### Step 1: STFT (Short-Time Fourier Transform)

Slide a window of **{config['features']['n_fft']} samples** across the audio,
hopping **{config['features']['hop_length']} samples** each time. At each
position, run an FFT (Fast Fourier Transform) to decompose that chunk into
its frequency components.

Think of it like this: if you pluck a guitar string, the FFT tells you
"there's energy at 440 Hz (the note A), plus some at 880 Hz, 1320 Hz..."
instead of just showing the raw vibration.

The result is a 2D grid: **frequency on one axis, time on the other**.

#### Step 2: Mel Filter Bank

Human hearing is **logarithmic** — we're much better at distinguishing 100 Hz
from 200 Hz than 8000 Hz from 8100 Hz. The Mel scale warps the frequency axis
to match how we actually perceive pitch.

We apply **{config['features']['n_mels']} triangular filters** spaced on the Mel
scale, collapsing 513 raw frequency bins down into
**{config['features']['n_mels']} Mel bands**. This reduces the data while
keeping the perceptually important information.

#### Step 3: Log Scale (dB)

Sound intensity varies over a **huge** range — a jet engine is about 1,000,000x
louder than a whisper in raw power. Taking the logarithm (converting to
decibels) compresses this, matching how our ears perceive loudness. Differences
in quiet sounds become just as visible as differences in loud sounds.

#### The result

A 2D "image" of shape **({config['features']['n_mels']} bands x
{config['features']['max_frames']} time frames)** — a compact fingerprint of
the entire 10-second audio clip. You can see it in the "Mel Spectrogram"
plot above when you analyze a sample.

---

#### Padding / Cropping

`pad_or_crop()` ensures every spectrogram is exactly
**{config['features']['max_frames']} frames** wide. Shorter clips get
zero-padded on the right; longer ones get trimmed. The neural network
needs fixed-size input — it can't handle variable widths.

#### Normalization

Before feeding features to the model, we apply **z-score normalization**:

```
normalized = (value - mean) / standard_deviation
```

This centers the data around zero with unit variance. Without normalization,
Mel bands with larger absolute values (e.g., low-frequency bands that carry
more energy) would dominate the training process, and the model would
essentially ignore quieter high-frequency bands where anomalies often appear.

**Important:** the mean and standard deviation are computed **only from
normal training samples** and saved in the model checkpoint. At inference
time, we apply the exact same transform — this way an anomaly's unusual
values don't get "normalized away."
        """)

    # ── 4. The Model ─────────────────────────────────────────────────
    with st.expander("4. The Model: What is an Autoencoder?"):
        st.markdown(f"""
This is the core ML concept in the project.

An **autoencoder** is a neural network with two halves:

1. **Encoder** — compresses the input into a tiny "summary" (the latent space)
2. **Decoder** — tries to reconstruct the original input from that summary

```
Input (128 x 313)  -->  Encoder  -->  Bottleneck (32 numbers)  -->  Decoder  -->  Output (128 x 313)
   40,064 values                         32 values                              40,064 values
```

The bottleneck is **intentionally tiny** — 32 numbers to represent a 40,064-value
spectrogram. The network is forced to learn what matters most.

#### The key insight: train only on normal sounds

We **never** show the model any anomalies during training. It only learns to
compress and reconstruct what normal machines sound like. After training:

- **Normal sound in** -> good reconstruction -> **low error**
- **Anomaly sound in** -> poor reconstruction (never learned this pattern) -> **high error**

The reconstruction error *is* the anomaly score. No labeled anomaly data needed!

This is called **unsupervised anomaly detection** — you only need examples of
"normal," not a catalog of every possible failure mode. In the real world,
this is a huge advantage because machines can fail in unpredictable ways.

---

#### What's inside the network

Each layer has a specific job:

| Layer | What it does | Why it's needed |
|---|---|---|
| **Conv1d** (1D convolution) | Slides a small kernel (size 7) across the time axis, learning local patterns | Captures time-frequency patterns like "if this frequency is active, the next frame probably looks like..." |
| **BatchNorm** | Normalizes layer outputs within each batch | Stabilizes training — prevents internal values from drifting to huge or tiny ranges |
| **ReLU** (`max(0, x)`) | Sets all negative values to zero | Adds non-linearity. Without it, stacking layers would just be one big linear transformation — no more powerful than a single layer |
| **Dropout** (10%) | Randomly disables neurons during training | Prevents overfitting — forces the network not to rely on any single neuron, making it more robust |
| **AdaptiveAvgPool1d(1)** | Averages across all {config['features']['max_frames']} time steps to produce one value per channel | This is the information bottleneck — {config['features']['max_frames']} frames collapse to just 1 |
| **Linear** (fully connected) | Standard matrix multiplication + bias | Maps between the pooled representation and the {config['model']['latent_dim']}-dimensional latent space |

#### The latent space

Those **{config['model']['latent_dim']} numbers** in the bottleneck are the most compressed
representation of the entire 10-second sound. Think of it as the network's
"summary" in its own language. Normal sounds cluster tightly together in
this 32-dimensional space; anomalies land in unfamiliar territory, and the
decoder doesn't know how to reconstruct them.

#### Model size

**{param_info['total_params']:,} parameters** x 4 bytes each = **{param_info['size_kb']:.1f} KB**.
That's smaller than a typical JPEG photo — intentionally tiny so it can
run on a microcontroller.
        """)

    # ── 5. Training ──────────────────────────────────────────────────
    with st.expander("5. Training: How the Model Learns"):
        st.markdown("""
#### The training loop

Training is an iterative process. Each round works like this:

```
1. Feed a batch of normal spectrograms into the model     (forward pass)
2. Compare the output to the input — compute the error    (loss function)
3. Figure out which weights caused the most error          (backpropagation)
4. Nudge those weights slightly to reduce the error        (optimizer step)
5. Repeat thousands of times
```

#### Loss function: MSE (Mean Squared Error)

```
loss = average of (original - reconstruction)^2 across all values
```

Squaring amplifies large errors — the network is penalized more for getting
something very wrong than for many small inaccuracies. This pushes it to
reconstruct the overall structure faithfully.

#### Optimizer: Adam

Plain gradient descent says "move weights downhill." Adam is smarter:

- It keeps a **running average of past gradients** (momentum) — like a ball
  rolling downhill that doesn't jerk left/right at every bump
- It keeps a **per-parameter learning rate** — features that rarely activate
  get bigger updates, frequent ones get smaller updates

This makes training faster and more stable than basic gradient descent.

#### Learning rate schedule

The learning rate controls how big each step is:

- **Too high** = the model overshoots and never converges (loss bounces around)
- **Too low** = training takes forever and might get stuck

We start at **0.001** and use **ReduceLROnPlateau**: if validation loss
hasn't improved for 5 epochs, cut the learning rate in half. Big steps
early (fast progress), small steps later (fine-tuning).

#### Early stopping

If validation loss doesn't improve for **10 consecutive epochs**, stop training.
This prevents **overfitting** — where the model memorizes the specific training
examples instead of learning general patterns. An overfit model scores perfectly
on training data but fails on new sounds.

#### Train / Validation split

90% of normal data **trains** the model (weights get updated). The other 10%
is **validation** — the model never trains on these, so their loss measures
how well it generalizes to sounds it hasn't seen. If training loss keeps
dropping but validation loss starts rising, the model is overfitting.

---

#### Setting the threshold

After training, we run all training samples through the model and collect
their reconstruction errors. The **95th percentile** of these errors becomes
the anomaly threshold:

- 95% of normal samples score below this -> labeled **NORMAL**
- Anomalies (which the model can't reconstruct well) score above it -> labeled **ANOMALY**

Why 95th and not 100th? Because a few normal samples might naturally have
slightly higher error, and we don't want to set the threshold so high that
real anomalies slip through. In production, you'd tune this based on the
cost of false positives vs missed detections.
        """)

    # ── 6. ONNX Export ───────────────────────────────────────────────
    with st.expander("6. ONNX: Making the Model Portable"):
        st.markdown("""
**PyTorch** is great for training — it's flexible, has auto-differentiation,
and a huge ecosystem. But it's a heavy framework (~2 GB installed). You
can't install PyTorch on a microcontroller.

**ONNX** (Open Neural Network Exchange) is a standardized format that
separates the model from the framework:

```
PyTorch model  -->  torch.onnx.export()  -->  autoencoder.onnx
```

The ONNX file contains:
- The **computation graph** — which operations happen in which order
- The **weights** — all the learned parameter values, baked in

Any ONNX-compatible runtime can load and execute this file:
- **ONNX Runtime** on a server or laptop (what the toggle in the sidebar uses)
- **TensorFlow Lite** on a phone or Raspberry Pi
- **TVM / microTVM** on a bare-metal microcontroller

This decoupling means you train once in PyTorch, then deploy
anywhere — no framework lock-in.

You can toggle between PyTorch and ONNX Runtime in the sidebar
to compare inference times. On CPU they're similar, but ONNX Runtime
applies graph-level optimizations (operator fusion, constant folding) that
can help on constrained devices.
        """)

    # ── 7. Edge Deployment ───────────────────────────────────────────
    with st.expander("7. Edge Deployment: Running on a Microcontroller"):
        st.markdown(f"""
"Edge" means running inference **on the device itself** — no cloud, no
internet, no server. Think a **$5 microcontroller** with a microphone, bolted
to a machine on the factory floor.

#### Why edge?

| | Cloud | Edge |
|---|---|---|
| **Latency** | 100-500ms round trip | <100ms local |
| **Privacy** | Audio leaves the factory | Audio never leaves the device |
| **Reliability** | Needs internet | Works offline |
| **Cost at scale** | Server bills grow with # of machines | One-time hardware cost |

#### The target: ARM Cortex-M4

This is a real microcontroller found in countless industrial sensors:

- **{config['edge']['flash_size_kb']} KB Flash** — persistent storage for the program + model weights
- **{config['edge']['ram_size_kb']} KB RAM** — volatile memory for inputs, activations, and outputs during inference
- **No GPU**, sometimes no floating-point unit
- Costs **~$3-5** in bulk

#### The memory budget challenge

The "Edge Deployment Analysis" section above calculates whether our model
actually fits on this device:

**Flash** (must hold the model permanently):
- Model weights: ~{param_info['size_kb']:.0f} KB in float32
- Runtime code (inference engine): ~20 KB
- Feature extraction (Mel spectrogram DSP): ~10 KB

**RAM** (must hold one inference pass at a time):
- Input spectrogram: {config['features']['n_mels']} x {config['features']['max_frames']} values
- Intermediate activations: the largest layer's output
- Output spectrogram: same size as input

At float32, our model is **~{param_info['size_kb']:.0f} KB** — way over the
{config['edge']['flash_size_kb']} KB Flash budget.

---

#### Quantization: the key to fitting

```
float32:  0.38172912  =  4 bytes per number
int8:     98           =  1 byte per number  (with a scale factor: 98 * 0.0039 ≈ 0.38)
```

**Quantization** replaces each 4-byte floating-point weight with a 1-byte
integer plus a shared scale factor. This cuts model size by **~4x**.

You lose a tiny bit of numerical precision, but for anomaly detection where
the decision is just "is the score above or below a threshold?", this
precision loss almost never matters in practice.

Even quantized, our model is tight for 256 KB Flash. Real edge deployments
would use:

- **Pruning** — remove weights close to zero (less important connections)
- **Knowledge distillation** — train a smaller "student" model to mimic a larger "teacher"
- **Architecture search** — find the smallest model that still hits accuracy targets
        """)

    # ── 8. The Full Pipeline ─────────────────────────────────────────
    with st.expander("8. The Full Pipeline: Putting It All Together"):
        st.markdown("""
Here's how every piece connects, from a sound wave hitting a microphone
to a NORMAL/ANOMALY verdict:

```
Microphone                Feature Extraction              Neural Network            Decision
----------                ------------------              --------------            --------
                          ┌─────────────┐
Raw audio  ──────────────>│    STFT      │
(160,000 samples)         │  (window +   │
                          │   FFT)       │
                          └──────┬───────┘
                                 │
                          ┌──────▼───────┐
                          │  Mel Filter  │
                          │  Bank (128   │
                          │  bands)      │
                          └──────┬───────┘
                                 │
                          ┌──────▼───────┐
                          │  Log scale   │
                          │  (decibels)  │
                          └──────┬───────┘
                                 │
                          ┌──────▼───────┐
                          │  Normalize   │               ┌──────────────┐
                          │  (z-score)   │──────────────>│  Autoencoder │
                          └──────────────┘               │              │
                          (128 x 313)                    │  Encoder     │
                                                         │    ↓         │
                                                         │  32-dim     │
                                                         │  latent     │
                                                         │    ↓         │
                          ┌──────────────┐               │  Decoder     │
                          │  Compare     │<──────────────│              │
                          │  original vs │               └──────────────┘
                          │  recon-      │
                          │  struction   │
                          └──────┬───────┘
                                 │
                          MSE error score
                                 │
                          ┌──────▼───────┐
                          │  Score >     │──── YES ──>   ANOMALY
                          │  threshold?  │
                          │              │──── NO ───>   NORMAL
                          └──────────────┘
```

The entire pipeline — from raw audio to binary verdict — runs in **<5 ms**
on a laptop CPU. On a microcontroller, with int8 quantization and fixed-point
DSP for the Mel extraction, the target is **<100 ms** — fast enough to
process audio in real time.

---

#### Key design principles

1. **Train on normal only** — you don't need to anticipate every failure mode
2. **Tiny model** — small enough for a $5 chip, but expressive enough to
   distinguish normal from anomalous patterns
3. **Fixed pipeline** — same DSP settings, same normalization, same model
   from training through deployment. One config file controls everything,
   preventing the #1 ML bug: training with one setting and inferring with another
4. **Reconstruction error as anomaly score** — simple, interpretable, and
   doesn't require any anomaly labels
        """)

    # ── 9. Key Vocabulary ────────────────────────────────────────────
    with st.expander("9. Glossary of Key Terms"):
        st.markdown("""
| Term | Meaning |
|---|---|
| **Anomaly detection** | Finding data points that don't match the expected pattern |
| **Autoencoder** | Neural network that compresses input to a small representation, then reconstructs it |
| **Backpropagation** | Algorithm that computes how much each weight contributed to the error, so we know how to adjust them |
| **Batch** | A group of training samples processed together (e.g., 16 spectrograms at once). Larger batches = more stable gradients, but use more memory |
| **BatchNorm** | Normalizes layer outputs within each batch. Stabilizes and accelerates training |
| **Bottleneck / Latent space** | The compressed middle layer of the autoencoder — forces the network to learn only the most important features |
| **Conv1d** | 1D convolution — slides a learned kernel across the time axis to detect local patterns |
| **Dropout** | Randomly disables neurons during training to prevent overfitting |
| **Early stopping** | Stop training when validation loss stops improving, to prevent overfitting |
| **Edge deployment** | Running ML models on the device itself (microcontroller, phone) instead of a cloud server |
| **Epoch** | One complete pass through all training data |
| **FFT (Fast Fourier Transform)** | Algorithm that decomposes a signal into its frequency components |
| **Flash memory** | Non-volatile storage on a microcontroller (persists without power). Holds the program and model weights |
| **Gradient descent** | Optimization algorithm that iteratively adjusts weights in the direction that reduces loss |
| **Harmonics** | Integer multiples of a fundamental frequency (e.g., 120 Hz fundamental has harmonics at 240, 360, 480 Hz) |
| **Inference** | Running a trained model on new data to get predictions (as opposed to training) |
| **Latent dim** | The number of values in the bottleneck layer (32 in this project) |
| **Learning rate** | How big each weight update step is. Too high = unstable, too low = slow |
| **Loss function** | Mathematical formula that measures how wrong the model's output is. Training minimizes this |
| **Mel scale** | A perceptual scale of pitch — warps frequencies to match how humans hear |
| **MSE (Mean Squared Error)** | Average of squared differences: `mean((original - predicted)^2)` |
| **ONNX** | Open Neural Network Exchange — a portable model format that works across frameworks |
| **Overfitting** | When a model memorizes training data instead of learning general patterns. Performs well on training data but poorly on new data |
| **Quantization** | Converting float32 weights (4 bytes) to int8 (1 byte) to shrink model size by ~4x |
| **RAM** | Volatile memory — holds temporary data during inference (inputs, activations, outputs) |
| **ReLU** | Activation function: `max(0, x)`. Adds non-linearity so the network can learn complex patterns |
| **Reconstruction error** | How different the autoencoder's output is from its input. High error = the model doesn't recognize this pattern |
| **Sample rate** | How many audio samples per second (16,000 Hz = 16,000 measurements per second) |
| **Spectrogram** | A 2D representation of audio: frequency vs time, with color/intensity showing energy |
| **STFT** | Short-Time Fourier Transform — applies FFT to overlapping windows of audio to get a time-frequency representation |
| **Threshold** | The reconstruction error cutoff. Above = anomaly, below = normal |
| **Unsupervised learning** | Training without labels — the model learns patterns from the data structure itself |
| **Validation set** | Data held out from training to measure generalization. The model never trains on these samples |
| **Z-score normalization** | `(value - mean) / std` — centers data at 0 with unit variance |
        """)


# ── Main App ─────────────────────────────────────────────────────────────────
def main():
    # Load resources
    config = load_config()
    model, threshold, norm_mean, norm_std, param_info, trained = load_pytorch_model(config)
    onnx_session = load_onnx_session()

    backend = render_sidebar(config, param_info, trained)

    # ── Header ───────────────────────────────────────────────────────────
    st.title("Edge Anomaly Detection for Industrial Equipment")
    st.markdown(
        "Upload an audio file or pick a synthetic sample below. "
        "The autoencoder scores reconstruction error — high error = anomaly."
    )

    # ── Top-level tabs ──────────────────────────────────────────────────
    tab_demo, tab_learn = st.tabs(["Try It", "How It Works"])

    with tab_learn:
        render_learning_guide(config, param_info)

    with tab_demo:
        pass  # content continues below (Streamlit renders in order)

    # ── Audio input (inside "Try It" tab context) ────────────────────
    audio = None
    sr = config["data"]["sample_rate"]
    source_label = ""

    with tab_demo:
        sub_upload, sub_samples = st.tabs(["Upload Audio", "Sample Library"])

        with sub_upload:
            uploaded = st.file_uploader(
                "Upload a .wav file (mono, any sample rate — resampled to 16 kHz)",
                type=["wav"],
            )
            if uploaded is not None:
                import librosa
                audio_bytes = uploaded.read()
                audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=DEFAULT_SR, mono=True, duration=DEFAULT_DURATION)
                source_label = uploaded.name

        with sub_samples:
            from src.demo_samples import SAMPLE_CATALOG, generate_sample

            st.markdown("**Synthetic industrial machine sounds** — generated on-the-fly for demo purposes.")
            cols = st.columns(3)
            for i, sample_info in enumerate(SAMPLE_CATALOG):
                col = cols[i % 3]
                with col:
                    is_anomaly = sample_info["type"] == "anomaly"
                    badge = "🔴" if is_anomaly else "🟢"
                    if st.button(f"{badge} {sample_info['name']}", key=f"sample_{i}", use_container_width=True):
                        audio = generate_sample(sample_info, sr=DEFAULT_SR, duration=DEFAULT_DURATION)
                        source_label = sample_info["name"]

    if audio is None:
        with tab_demo:
            st.info("Select a sample above or upload your own .wav file to get started.")
        st.stop()

    # ── Processing (all inside "Try It" tab) ─────────────────────────────
    with tab_demo:
        st.markdown("---")
        st.subheader(f"Analyzing: {source_label}")

        # Audio player
        import soundfile as sf_lib
        wav_buffer = io.BytesIO()
        sf_lib.write(wav_buffer, audio, sr, format="WAV")
        wav_buffer.seek(0)
        st.audio(wav_buffer, format="audio/wav", sample_rate=sr)

        # Feature extraction
        mel_raw = extract_features(audio, sr, config)
        mel_normalized = normalize(mel_raw.copy(), norm_mean, norm_std)

        # ── Visualization ────────────────────────────────────────────
        col_wave, col_spec = st.columns(2)

        with col_wave:
            fig_wave = plot_waveform(audio, sr, title="Waveform")
            st.pyplot(fig_wave)
            plt.close(fig_wave)

        with col_spec:
            fig_spec = plot_spectrogram(
                mel_raw, sr, config["features"]["hop_length"],
                title="Mel Spectrogram (log-dB)",
            )
            st.pyplot(fig_spec)
            plt.close(fig_spec)

        # ── Inference ────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("Anomaly Detection")

        features_np = mel_normalized[np.newaxis, :, :].astype(np.float32)

        if backend == "ONNX Runtime" and onnx_session is not None:
            reconstruction_np, latency_ms = run_onnx_inference(onnx_session, features_np)
            backend_label = "ONNX Runtime"
        else:
            features_tensor = torch.FloatTensor(features_np)
            reconstruction_tensor, latency_ms = run_pytorch_inference(model, features_tensor)
            reconstruction_np = reconstruction_tensor.numpy()
            backend_label = "PyTorch (float32)"

        score = compute_anomaly_score(features_np, reconstruction_np)

        # Score gauge
        fig_gauge = plot_score_gauge(score, threshold, trained)
        st.pyplot(fig_gauge)
        plt.close(fig_gauge)

        # Metrics row
        m1, m2, m3, m4 = st.columns(4)
        is_anomaly = score > threshold
        m1.metric("Score", f"{score:.6f}")
        m2.metric("Threshold", f"{threshold:.6f}")
        m3.metric("Verdict", "ANOMALY" if is_anomaly else "NORMAL")
        m4.metric("Latency", f"{latency_ms:.2f} ms", help=f"Backend: {backend_label}")

        # Reconstruction comparison
        with st.expander("Reconstruction Details", expanded=True):
            fig_recon = plot_reconstruction_comparison(
                features_np[0], reconstruction_np[0],
                config["features"]["hop_length"], sr,
            )
            st.pyplot(fig_recon)
            plt.close(fig_recon)

        # ── Edge Deployment Info ─────────────────────────────────────
        with st.expander("Edge Deployment Analysis"):
            from src.edge import generate_memory_budget
            from src.model import count_parameters

            edge_cfg = config["edge"]
            input_shape = (1, config["features"]["n_mels"], config["features"]["max_frames"])

            if os.path.exists(MODEL_ONNX_PATH):
                model_kb = os.path.getsize(MODEL_ONNX_PATH) / 1024
                size_label = "ONNX"
            else:
                model_kb = param_info["size_kb"]
                size_label = "float32 estimate"

            budget = generate_memory_budget(
                model_size_kb=model_kb,
                input_shape=input_shape,
                flash_size_kb=edge_cfg["flash_size_kb"],
                ram_size_kb=edge_cfg["ram_size_kb"],
                target_device=edge_cfg["target_device"],
            )

            c1, c2 = st.columns(2)

            with c1:
                st.markdown(f"**Flash Memory** ({edge_cfg['flash_size_kb']} KB)")
                fl = budget["flash"]
                st.progress(min(fl["utilization_pct"] / 100, 1.0))
                st.text(f"Used: {fl['used_kb']:.1f} KB ({fl['utilization_pct']:.1f}%)")
                for k, v in fl["breakdown"].items():
                    st.text(f"  {k}: {v:.1f} KB")

            with c2:
                st.markdown(f"**RAM — int8 path** ({edge_cfg['ram_size_kb']} KB)")
                rm = budget["ram_int8"]
                st.progress(min(rm["utilization_pct"] / 100, 1.0))
                st.text(f"Used: {rm['used_kb']:.1f} KB ({rm['utilization_pct']:.1f}%)")
                for k, v in rm["breakdown"].items():
                    st.text(f"  {k}: {v:.1f} KB")

            fit_flash = "Yes" if fl["fits"] else "No"
            fit_ram = "Yes" if rm["fits"] else "No"
            st.markdown(
                f"**Target: {edge_cfg['target_device']}** | "
                f"Flash fits: **{fit_flash}** | RAM (int8) fits: **{fit_ram}** | "
                f"Model size ({size_label}): **{model_kb:.1f} KB**"
            )

        # ── Architecture Diagram ─────────────────────────────────────
        with st.expander("Model Architecture"):
            st.code("""
Input (128 Mel bands, 313 time frames)
  |
  v
+---------------------------------+
|  ENCODER                        |
|  Conv1D(128 -> 64, k=7)        |
|  BatchNorm1d -> ReLU            |
|  Conv1D(64 -> 32, k=7)         |
|  BatchNorm1d -> ReLU            |
|  AdaptiveAvgPool1d(1)           |
|  Linear(32 -> 32)               | <- Latent Space
+---------------------------------+
  |
  v
+---------------------------------+
|  DECODER                        |
|  Linear(32 -> 32)               |
|  Expand -> (32, 313)            |
|  Conv1D(32 -> 64, k=7)         |
|  BatchNorm1d -> ReLU            |
|  Conv1D(64 -> 128, k=7)        | <- Reconstruction
+---------------------------------+
  |
  v
Output (128, 313)

Loss = MSE(Input, Output)
Anomaly = Loss > Threshold
            """, language=None)

            st.markdown(
                f"**Parameters:** {param_info['total_params']:,} | "
                f"**Size (float32):** {param_info['size_kb']:.1f} KB | "
                f"**Latent dim:** {config['model']['latent_dim']}"
            )


if __name__ == "__main__":
    main()
