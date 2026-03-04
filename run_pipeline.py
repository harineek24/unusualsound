#!/usr/bin/env python3
"""
End-to-end anomaly detection pipeline.

Usage:
    python run_pipeline.py --config configs/default.yaml

Steps:
    1. Download MIMII dataset (if not present)
    2. Extract DSP features (Mel spectrograms)
    3. Train autoencoder on normal data
    4. Evaluate on test set (normal + anomaly)
    5. Export to ONNX and TFLite
    6. Profile inference latency
    7. Generate memory budget report
    8. Save all plots and results
"""

import argparse
import json
from pathlib import Path

import yaml
import numpy as np

from src.dataset import download_mimii
from src.train import train
from src.evaluate import evaluate_model, generate_all_plots
from src.convert import export_onnx, validate_onnx, export_tflite_simple, compare_model_sizes
from src.edge import profile_onnx_inference, generate_memory_budget
from src.model import count_parameters


def main():
    parser = argparse.ArgumentParser(description="Anomaly Detection Pipeline")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip dataset download")
    parser.add_argument("--skip-convert", action="store_true",
                        help="Skip model conversion (ONNX/TFLite)")
    parser.add_argument("--skip-profile", action="store_true",
                        help="Skip inference profiling")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    print("=" * 60)
    print("  Anomaly Detection for Industrial Equipment")
    print("  Machine Type: {}".format(config["data"]["machine_type"]))
    print("=" * 60)

    # Step 1: Download data
    if not args.skip_download:
        print("\n[Step 1/7] Downloading dataset...")
        data_path = download_mimii(
            config["data"]["machine_type"],
            config["data"]["data_dir"],
        )
        data_dir = str(data_path)
    else:
        print("\n[Step 1/7] Skipping download.")
        data_dir = config["data"]["data_dir"]

    # Step 2-3: Train (includes feature extraction)
    print("\n[Step 2/7] Extracting features & training model...")
    result = train(config, data_dir=data_dir)

    model = result["model"]
    history = result["history"]
    threshold = result["threshold"]
    loaders = result["loaders"]
    device = result["device"]
    param_info = result["param_info"]

    # Step 4: Evaluate
    print("\n[Step 3/7] Evaluating on test set...")
    eval_results = evaluate_model(model, loaders["test"], threshold, device)

    # Step 5: Generate plots
    print("\n[Step 4/7] Generating plots...")
    generate_all_plots(eval_results, history, model, loaders["test"], device)

    # Step 5: Convert models
    input_shape = (1, config["features"]["n_mels"], config["features"]["max_frames"])

    if not args.skip_convert:
        print("\n[Step 5/7] Exporting models...")

        # ONNX
        onnx_info = export_onnx(model, input_shape)
        validate_onnx(model, onnx_info["path"], input_shape)

        # TFLite
        calibration_data = None
        if "train" in loaders:
            # Get some training data for calibration
            for batch in loaders["train"]:
                if isinstance(batch, (list, tuple)):
                    calibration_data = batch[0].numpy()
                else:
                    calibration_data = batch.numpy()
                break

        tflite_info = export_tflite_simple(
            model, input_shape,
            calibration_data=calibration_data,
        )

        compare_model_sizes(
            "models/autoencoder.pth",
            onnx_info.get("path"),
            tflite_info.get("path"),
        )
    else:
        print("\n[Step 5/7] Skipping model conversion.")
        onnx_info = None
        tflite_info = None

    # Step 6: Profile inference
    if not args.skip_profile and onnx_info:
        print("\n[Step 6/7] Profiling inference...")
        onnx_latency = profile_onnx_inference(onnx_info["path"], input_shape)
    else:
        print("\n[Step 6/7] Skipping profiling.")
        onnx_latency = None

    # Step 7: Memory budget
    print("\n[Step 7/7] Generating memory budget...")
    model_size_kb = param_info["size_kb"]
    if tflite_info and "size_kb" in tflite_info:
        model_size_kb = tflite_info["size_kb"]  # Use quantized size

    edge_cfg = config["edge"]
    budget = generate_memory_budget(
        model_size_kb=model_size_kb,
        input_shape=input_shape,
        flash_size_kb=edge_cfg["flash_size_kb"],
        ram_size_kb=edge_cfg["ram_size_kb"],
        target_device=edge_cfg["target_device"],
    )

    # Save results summary
    results_summary = {
        "model": {
            "type": config["model"]["type"],
            "parameters": param_info,
        },
        "evaluation": {
            "auc": float(eval_results.get("auc", 0)),
            "f1": float(eval_results.get("f1", 0)),
            "precision": float(eval_results.get("precision", 0)),
            "recall": float(eval_results.get("recall", 0)),
            "threshold": float(threshold),
        },
        "conversion": {
            "onnx": onnx_info,
            "tflite": tflite_info,
        },
        "inference": {
            "onnx_latency": onnx_latency,
        },
        "edge": {
            "flash_fits": budget["flash"]["fits"],
            "ram_int8_fits": budget["ram_int8"]["fits"],
            "flash_utilization_pct": budget["flash"]["utilization_pct"],
            "ram_int8_utilization_pct": budget["ram_int8"]["utilization_pct"],
        },
    }

    results_path = Path("models") / "results.json"
    with open(results_path, "w") as f:
        json.dump(results_summary, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
