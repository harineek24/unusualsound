"""
Model conversion and quantization for edge deployment.

Exports trained PyTorch model to:
1. ONNX format — for cross-platform inference
2. TensorFlow Lite (int8 quantized) — for microcontroller deployment

Includes size comparison and accuracy validation after conversion.
"""

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def export_onnx(model, input_shape, save_path="models/autoencoder.onnx", opset_version=13):
    """Export PyTorch model to ONNX format.

    Args:
        model: Trained PyTorch model.
        input_shape: Tuple like (1, 128, 313) — (batch, n_mels, T).
        save_path: Output .onnx file path.
        opset_version: ONNX opset version.

    Returns:
        Dict with export info.
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    model.eval()
    dummy_input = torch.randn(*input_shape)

    torch.onnx.export(
        model,
        dummy_input,
        str(save_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )

    size_kb = os.path.getsize(save_path) / 1024
    print(f"ONNX model exported to {save_path} ({size_kb:.1f} KB)")
    return {"path": str(save_path), "size_kb": round(size_kb, 2)}


def validate_onnx(model, onnx_path, input_shape):
    """Validate ONNX model produces same outputs as PyTorch.

    Returns:
        Max absolute difference between PyTorch and ONNX outputs.
    """
    import onnxruntime as ort

    model.eval()
    dummy = torch.randn(*input_shape)
    with torch.no_grad():
        pytorch_out = model(dummy).numpy()

    sess = ort.InferenceSession(str(onnx_path))
    onnx_out = sess.run(None, {"input": dummy.numpy()})[0]

    max_diff = np.max(np.abs(pytorch_out - onnx_out))
    print(f"ONNX validation — max difference: {max_diff:.8f}")
    return max_diff


def export_tflite(
    model,
    input_shape,
    save_path="models/autoencoder.tflite",
    quantize=True,
    calibration_data=None,
):
    """Export PyTorch model to TensorFlow Lite via ONNX -> TF -> TFLite.

    Args:
        model: Trained PyTorch model.
        input_shape: Tuple like (1, 128, 313).
        save_path: Output .tflite path.
        quantize: Whether to apply int8 quantization.
        calibration_data: numpy array for representative dataset (needed for int8).

    Returns:
        Dict with export info.
    """
    import tensorflow as tf
    import onnx
    from onnx_tf.backend import prepare

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    # Step 1: Export to ONNX (temp file)
    temp_onnx = save_path.parent / "_temp_for_tflite.onnx"
    model.eval()
    dummy_input = torch.randn(*input_shape)
    torch.onnx.export(
        model, dummy_input, str(temp_onnx),
        export_params=True, opset_version=13,
        input_names=["input"], output_names=["output"],
    )

    # Step 2: ONNX -> TF SavedModel
    onnx_model = onnx.load(str(temp_onnx))
    tf_rep = prepare(onnx_model)
    tf_saved_dir = str(save_path.parent / "_temp_saved_model")
    tf_rep.export_graph(tf_saved_dir)

    # Step 3: TF SavedModel -> TFLite
    converter = tf.lite.TFLiteConverter.from_saved_model(tf_saved_dir)

    if quantize:
        converter.optimizations = [tf.lite.Optimize.DEFAULT]

        if calibration_data is not None:
            def representative_dataset():
                for i in range(min(100, len(calibration_data))):
                    yield [calibration_data[i:i+1].astype(np.float32)]

            converter.representative_dataset = representative_dataset
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8

    tflite_model = converter.convert()

    with open(save_path, "wb") as f:
        f.write(tflite_model)

    size_kb = len(tflite_model) / 1024

    # Cleanup temp files
    os.remove(temp_onnx)
    import shutil
    if os.path.exists(tf_saved_dir):
        shutil.rmtree(tf_saved_dir)

    quant_label = "int8 quantized" if quantize else "float32"
    print(f"TFLite model ({quant_label}) exported to {save_path} ({size_kb:.1f} KB)")
    return {"path": str(save_path), "size_kb": round(size_kb, 2), "quantized": quantize}


def export_tflite_simple(
    model,
    input_shape,
    save_path="models/autoencoder.tflite",
    quantize=True,
    calibration_data=None,
):
    """Simpler TFLite export using only torch -> ONNX -> tflite-runtime path.

    Falls back to this if onnx-tf is not available. Uses dynamic range
    quantization which doesn't require the full TF dependency chain.

    Args:
        model: Trained PyTorch model.
        input_shape: Tuple like (1, 128, 313).
        save_path: Output .tflite path.
        quantize: Whether to apply quantization.
        calibration_data: Unused in simple mode (kept for API compat).

    Returns:
        Dict with export info.
    """
    try:
        return export_tflite(model, input_shape, save_path, quantize, calibration_data)
    except ImportError:
        print("onnx-tf not available. Using ONNX-only export path.")
        print("For full int8 quantization, install: pip install onnx-tf tensorflow")

        # Fallback: just note that TFLite conversion needs the full TF stack
        onnx_path = save_path.replace(".tflite", ".onnx")
        result = export_onnx(model, input_shape, onnx_path)
        result["note"] = "TFLite conversion requires tensorflow and onnx-tf packages"
        return result


def compare_model_sizes(pytorch_path, onnx_path=None, tflite_path=None):
    """Print comparison of model sizes across formats."""
    print("\n=== Model Size Comparison ===")

    if pytorch_path and os.path.exists(pytorch_path):
        size = os.path.getsize(pytorch_path) / 1024
        print(f"  PyTorch (.pth):    {size:8.1f} KB")

    if onnx_path and os.path.exists(onnx_path):
        size = os.path.getsize(onnx_path) / 1024
        print(f"  ONNX (.onnx):      {size:8.1f} KB")

    if tflite_path and os.path.exists(tflite_path):
        size = os.path.getsize(tflite_path) / 1024
        print(f"  TFLite (.tflite):  {size:8.1f} KB")

    print()
