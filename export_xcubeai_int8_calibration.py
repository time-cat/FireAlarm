"""
export_xcubeai_int8_calibration.py
=================================

Collect all fused `.npy` files under `dataset_fused/`, stack them into a single
calibration tensor, and save it as one `.npy` file for X-CUBE-AI int8
quantization.

Default output format is NCHW:
    (N, 4, 64, 48)

Input assumptions:
  - Each sample is a fused tensor saved by `preprocess.py`
  - Per-sample shape is `(64, 48, 4)` or `(4, 64, 48)`
  - Values are float32 in `[0, 1]`

Examples:
  python export_xcubeai_int8_calibration.py
  python export_xcubeai_int8_calibration.py --output calibration_samples.npy
  python export_xcubeai_int8_calibration.py --labels-output calibration_labels.npy
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np


CLASS_NAMES = ["normal", "warning", "fire"]


def collect_npy_files(root_dir: Path) -> List[Tuple[Path, int]]:
    """Collect all .npy files under dataset_fused and attach class labels."""
    samples: List[Tuple[Path, int]] = []

    for label, cls_name in enumerate(CLASS_NAMES):
        cls_dir = root_dir / cls_name
        if not cls_dir.is_dir():
            print(f"[WARN] Class directory not found: {cls_dir}")
            continue

        files = sorted(cls_dir.glob("*.npy"))
        for fpath in files:
            samples.append((fpath, label))

    return samples


def load_sample(path: Path) -> np.ndarray:
    """Load one sample and convert it."""
    arr = np.load(path)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D array from {path}, got shape {arr.shape}")
    arr = np.transpose(arr, (2, 0, 1))
    return arr.astype(np.float32, copy=False)


def stack_all_samples(samples: List[Tuple[Path, int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Stack all samples into a single calibration tensor and labels array."""
    if not samples:
        raise RuntimeError("No .npy files found under dataset_fused/")

    inputs: List[np.ndarray] = []
    labels: List[int] = []

    for path, label in samples:
        inputs.append(load_sample(path))
        labels.append(label)

    stacked = np.stack(inputs, axis=0)
    label_array = np.asarray(labels, dtype=np.int64)
    return stacked, label_array


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export all fused dataset samples into one stacked .npy file for X-CUBE-AI."
    )
    parser.add_argument(
        "--input-root",
        type=str,
        default="dataset_fused",
        help="Root directory containing normal/warning/fire subfolders (default: dataset_fused)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="xcubeai_samples.npy",
        help="Output .npy file path (default: xcubeai_samples.npy)",
    )
    parser.add_argument(
        "--labels-output",
        type=str,
        default=None,
        help="Optional output path for labels (.npy).",
    )
    args = parser.parse_args()

    root_dir = Path(args.input_root)
    samples = collect_npy_files(root_dir)
    stacked, labels = stack_all_samples(samples)

    np.save(args.output, stacked)
    if args.labels_output:
        np.save(args.labels_output, labels)

    class_counts = {name: 0 for name in CLASS_NAMES}
    for _, label in samples:
        class_counts[CLASS_NAMES[label]] += 1

    print("[INFO] X-CUBE-AI calibration export complete")
    print(f"[INFO] Input root   : {root_dir}")
    print(f"[INFO] Exported     : {len(samples)} samples")
    print(
        f"[INFO] Class counts : normal={class_counts['normal']}, "
        f"warning={class_counts['warning']}, fire={class_counts['fire']}"
    )
    print(f"[INFO] Data shape   : {stacked.shape}")
    print(f"[INFO] Data dtype   : {stacked.dtype}")
    print(f"[INFO] Data saved to: {args.output}")
    if args.labels_output:
        print(f"[INFO] Labels saved to: {args.labels_output}")


if __name__ == "__main__":
    main()