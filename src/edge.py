"""
Edge deployment simulation and profiling.

Simulates running the anomaly detection model on resource-constrained
hardware. Profiles inference latency, memory usage, and generates
a hardware feasibility report for Cortex-M4 class devices.
"""

import os
import time
from pathlib import Path

import numpy as np


def profile_onnx_inference(onnx_path, input_shape, n_runs=100):
    """Profile ONNX Runtime inference latency.

    Args:
        onnx_path: Path to .onnx model.
        input_shape: Input tensor shape (1, n_mels, T).
        n_runs: Number of inference runs for timing.

    Returns:
        Dict with latency statistics.
    """
    import onnxruntime as ort

    sess = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )

    dummy = np.random.randn(*input_shape).astype(np.float32)

    # Warmup
    for _ in range(10):
        sess.run(None, {"input": dummy})

    # Benchmark
    latencies = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        sess.run(None, {"input": dummy})
        latencies.append((time.perf_counter() - t0) * 1000)  # ms

    latencies = np.array(latencies)
    result = {
        "format": "ONNX",
        "mean_ms": round(float(latencies.mean()), 3),
        "std_ms": round(float(latencies.std()), 3),
        "min_ms": round(float(latencies.min()), 3),
        "max_ms": round(float(latencies.max()), 3),
        "p50_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "p99_ms": round(float(np.percentile(latencies, 99)), 3),
        "n_runs": n_runs,
    }

    print(f"\nONNX Inference Latency ({n_runs} runs):")
    print(f"  Mean:  {result['mean_ms']:.3f} ms")
    print(f"  Std:   {result['std_ms']:.3f} ms")
    print(f"  P50:   {result['p50_ms']:.3f} ms")
    print(f"  P95:   {result['p95_ms']:.3f} ms")
    print(f"  P99:   {result['p99_ms']:.3f} ms")

    return result


def profile_tflite_inference(tflite_path, n_runs=100):
    """Profile TFLite interpreter inference latency.

    Args:
        tflite_path: Path to .tflite model.
        n_runs: Number of inference runs.

    Returns:
        Dict with latency statistics.
    """
    import tensorflow as tf

    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    input_shape = input_details[0]["shape"]
    input_dtype = input_details[0]["dtype"]

    dummy = np.random.randn(*input_shape).astype(input_dtype)

    # Warmup
    for _ in range(10):
        interpreter.set_tensor(input_details[0]["index"], dummy)
        interpreter.invoke()

    # Benchmark
    latencies = []
    for _ in range(n_runs):
        interpreter.set_tensor(input_details[0]["index"], dummy)
        t0 = time.perf_counter()
        interpreter.invoke()
        latencies.append((time.perf_counter() - t0) * 1000)

    latencies = np.array(latencies)
    result = {
        "format": "TFLite",
        "mean_ms": round(float(latencies.mean()), 3),
        "std_ms": round(float(latencies.std()), 3),
        "min_ms": round(float(latencies.min()), 3),
        "max_ms": round(float(latencies.max()), 3),
        "p50_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "p99_ms": round(float(np.percentile(latencies, 99)), 3),
        "n_runs": n_runs,
        "quantized": input_dtype != np.float32,
    }

    print(f"\nTFLite Inference Latency ({n_runs} runs):")
    print(f"  Mean:  {result['mean_ms']:.3f} ms")
    print(f"  Std:   {result['std_ms']:.3f} ms")
    print(f"  P50:   {result['p50_ms']:.3f} ms")
    print(f"  P95:   {result['p95_ms']:.3f} ms")

    return result


def generate_memory_budget(
    model_size_kb,
    input_shape,
    flash_size_kb=256,
    ram_size_kb=64,
    target_device="Cortex-M4",
):
    """Generate memory budget analysis for edge deployment.

    Args:
        model_size_kb: Model file size in KB.
        input_shape: Input tensor shape (1, n_mels, T).
        flash_size_kb: Target device flash memory in KB.
        ram_size_kb: Target device RAM in KB.
        target_device: Target hardware name.

    Returns:
        Dict with memory budget breakdown.
    """
    # Estimate memory requirements
    n_mels = input_shape[1]
    n_frames = input_shape[2]

    # Input buffer: float32 or int8
    input_buffer_kb = (n_mels * n_frames * 4) / 1024  # float32
    input_buffer_int8_kb = (n_mels * n_frames) / 1024  # int8

    # Output buffer (same size as input for autoencoder)
    output_buffer_kb = input_buffer_kb
    output_buffer_int8_kb = input_buffer_int8_kb

    # Intermediate activations (rough estimate: 2x largest layer)
    activation_buffer_kb = input_buffer_kb * 2

    # TFLite Micro runtime overhead
    runtime_overhead_kb = 20  # approximate

    # DSP buffers (FFT, mel filterbank)
    fft_buffer_kb = (1024 * 4) / 1024  # n_fft * sizeof(float)
    mel_filterbank_kb = (n_mels * (1024 // 2 + 1) * 4) / 1024

    # Flash budget
    flash_usage = {
        "model_weights": model_size_kb,
        "tflite_runtime": 50,  # TFLite Micro runtime code
        "dsp_code": 15,
        "application_code": 20,
    }
    flash_total = sum(flash_usage.values())

    # RAM budget (float32 path)
    ram_usage_f32 = {
        "input_buffer": input_buffer_kb,
        "output_buffer": output_buffer_kb,
        "activations": activation_buffer_kb,
        "runtime_overhead": runtime_overhead_kb,
        "fft_buffer": fft_buffer_kb,
        "mel_filterbank": mel_filterbank_kb,
    }
    ram_total_f32 = sum(ram_usage_f32.values())

    # RAM budget (int8 path)
    ram_usage_int8 = {
        "input_buffer": input_buffer_int8_kb,
        "output_buffer": output_buffer_int8_kb,
        "activations": activation_buffer_kb / 4,
        "runtime_overhead": runtime_overhead_kb,
        "fft_buffer": fft_buffer_kb,
        "mel_filterbank": mel_filterbank_kb,
    }
    ram_total_int8 = sum(ram_usage_int8.values())

    budget = {
        "target_device": target_device,
        "flash": {
            "available_kb": flash_size_kb,
            "used_kb": round(flash_total, 1),
            "remaining_kb": round(flash_size_kb - flash_total, 1),
            "utilization_pct": round(flash_total / flash_size_kb * 100, 1),
            "breakdown": {k: round(v, 1) for k, v in flash_usage.items()},
            "fits": flash_total <= flash_size_kb,
        },
        "ram_float32": {
            "available_kb": ram_size_kb,
            "used_kb": round(ram_total_f32, 1),
            "remaining_kb": round(ram_size_kb - ram_total_f32, 1),
            "utilization_pct": round(ram_total_f32 / ram_size_kb * 100, 1),
            "breakdown": {k: round(v, 1) for k, v in ram_usage_f32.items()},
            "fits": ram_total_f32 <= ram_size_kb,
        },
        "ram_int8": {
            "available_kb": ram_size_kb,
            "used_kb": round(ram_total_int8, 1),
            "remaining_kb": round(ram_size_kb - ram_total_int8, 1),
            "utilization_pct": round(ram_total_int8 / ram_size_kb * 100, 1),
            "breakdown": {k: round(v, 1) for k, v in ram_usage_int8.items()},
            "fits": ram_total_int8 <= ram_size_kb,
        },
    }

    _print_memory_budget(budget)
    return budget


def _print_memory_budget(budget):
    """Pretty-print memory budget report."""
    dev = budget["target_device"]
    print(f"\n{'='*60}")
    print(f"  Memory Budget — {dev}")
    print(f"{'='*60}")

    # Flash
    fl = budget["flash"]
    print(f"\n  FLASH ({fl['available_kb']} KB available)")
    print(f"  {'─'*40}")
    for name, kb in fl["breakdown"].items():
        bar = "█" * int(kb / fl["available_kb"] * 30)
        print(f"    {name:<25} {kb:6.1f} KB  {bar}")
    print(f"  {'─'*40}")
    status = "✓ FITS" if fl["fits"] else "✗ EXCEEDS"
    print(f"    {'TOTAL':<25} {fl['used_kb']:6.1f} KB  ({fl['utilization_pct']}%) {status}")
    print(f"    {'Remaining':<25} {fl['remaining_kb']:6.1f} KB")

    # RAM (int8)
    rm = budget["ram_int8"]
    print(f"\n  RAM — int8 path ({rm['available_kb']} KB available)")
    print(f"  {'─'*40}")
    for name, kb in rm["breakdown"].items():
        bar = "█" * int(kb / rm["available_kb"] * 30)
        print(f"    {name:<25} {kb:6.1f} KB  {bar}")
    print(f"  {'─'*40}")
    status = "✓ FITS" if rm["fits"] else "✗ EXCEEDS"
    print(f"    {'TOTAL':<25} {rm['used_kb']:6.1f} KB  ({rm['utilization_pct']}%) {status}")
    print(f"    {'Remaining':<25} {rm['remaining_kb']:6.1f} KB")

    # RAM (float32)
    rm32 = budget["ram_float32"]
    print(f"\n  RAM — float32 path ({rm32['available_kb']} KB available)")
    print(f"  {'─'*40}")
    status = "✓ FITS" if rm32["fits"] else "✗ EXCEEDS"
    print(f"    {'TOTAL':<25} {rm32['used_kb']:6.1f} KB  ({rm32['utilization_pct']}%) {status}")

    print(f"\n{'='*60}\n")
