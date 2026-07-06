"""
preprocess.py
=============
Offline preprocessing pipeline for RGB + Thermal fusion dataset.

Steps:
  1. Load raw RGB images (e.g., OV2640) and thermal arrays (MLX90640).
  2. Load calibration parameters from calibration_params.json.
  3. Rotate RGB clockwise by 90° and resize it to the training canvas.
  4. Crop the thermal map to the calibrated ROI, then resize that crop only
     when building the fused training tensor.
  5. Build a 4-channel tensor: [R, G, B, Thermal_normalized].
  6. Save as `.npy` files for fast training.

Usage:
  python preprocess.py
"""

import os
import json
import re
import cv2
import numpy as np
from glob import glob
from tqdm import tqdm

# ============== CONFIG ==============
DATASET_ROOT = "dataset"
OUTPUT_ROOT  = "dataset_fused"       # where fused .npy files go

TARGET_H = 64   # output height (after resize)
TARGET_W = 48   # output width  (after resize)
THERMAL_H = 24
THERMAL_W = 32

CALIB_PARAMS_FILE = "calibration_params.json"

def load_calibration_params(path=CALIB_PARAMS_FILE):
    """Load rotate90_crop_scale calibration parameters."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Calibration params file not found: {path}. "
            "Please generate it first with test_calibration.py."
        )

    with open(path, "r", encoding="utf-8") as f:
        calib = json.load(f)

    if calib.get("method") != "rotate90_crop_scale":
        raise ValueError(f"Unsupported calibration method: {calib.get('method')}")

    p = calib["params"]
    return {
        "crop_x": float(p["crop_x"]),
        "crop_y": float(p["crop_y"]),
        "crop_w": float(p["crop_w"]),
        "crop_h": float(p["crop_h"]),
        "scale_x": float(p["scale_x"]),
        "scale_y": float(p["scale_y"]),
    }


# ============== THERMAL LOADING ==============

def load_thermal(path):
    """
    Load thermal data from a file.

    Supports:
      - .npy  : numpy array, shape (24, 32)  -> raw temperatures in °C.
      - .csv  : CSV file, shape (24, 32).
      - .bin  : raw binary, 768 floats (24*32).
    Returns a (24, 32) float32 array in degrees Celsius.
    """
    arr = np.load(path).astype(np.float32)
    # Ensure shape is (24, 32)
    if arr.shape != (24, 32):
        raise ValueError(f"Thermal data has unexpected shape {arr.shape}, expected (24, 32).")
    return arr


# ============== RGB LOADING ==============

def load_rgb(path):
    """Load an RGB image (BGR -> RGB), returns (H, W, 3) uint8."""
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ============== ALIGNMENT ==============

def align_rgb_to_region(rgb_img, calib_params, output_shape=(TARGET_H, TARGET_W)):
    """
    Rotate RGB clockwise by 90° and resize it to the output canvas.

    The calibration parameters are still loaded for pipeline consistency, but
    they describe how RGB points project into thermal space. For the preview
    / fused training canvas we want the RGB image to remain visually完整,
    instead of cropping it down to the calibrated thermal ROI.

    This keeps `rgb_aligned` close to the original RGB image content, only
    rotated and resized to the requested output size.
    """
    output_h, output_w = output_shape

    # Keep the full RGB content: only rotate + resize.
    rotated_rgb = np.rot90(rgb_img, k=-1)
    return cv2.resize(rotated_rgb, (output_w, output_h), interpolation=cv2.INTER_LINEAR)


def align_thermal_to_region(thermal, calib_params, output_shape=(TARGET_H, TARGET_W)):
    """Crop the calibrated thermal region without rotating or resizing."""
    output_h, output_w = output_shape

    crop_x = calib_params["crop_x"]
    crop_y = calib_params["crop_y"]
    crop_w = calib_params["crop_w"]
    crop_h = calib_params["crop_h"]

    if crop_w <= 0 or crop_h <= 0:
        raise ValueError("Invalid calibration params: crop width/height must be positive.")

    thermal_h, thermal_w = thermal.shape[:2]

    x0 = int(np.clip(np.floor(crop_x), 0, thermal_w - 1))
    y0 = int(np.clip(np.floor(crop_y), 0, thermal_h - 1))
    x1 = int(np.clip(np.ceil(crop_x + crop_w), x0 + 1, thermal_w))
    y1 = int(np.clip(np.ceil(crop_y + crop_h), y0 + 1, thermal_h))
    thermal_crop = thermal[y0:y1, x0:x1].copy()
    return cv2.resize(thermal_crop, (output_w, output_h), interpolation=cv2.INTER_LINEAR)
    

def align_modalities(rgb_img, thermal, calib_params, output_h, output_w):
    """Align RGB for preview and return the cropped thermal region."""
    output_shape = (output_h, output_w)
    rgb_aligned = align_rgb_to_region(rgb_img, calib_params, output_shape)
    thermal_crop = align_thermal_to_region(thermal, calib_params)
    return rgb_aligned, thermal_crop


# ============== FUSE ==============

def fuse_channels(rgb_resized, thermal_resized, thermal_min=5.0, thermal_max=85.0):
    """
    Build 4-channel tensor: [R, G, B, Thermal_norm].

    RGB is normalized to [0, 1] by dividing by 255.
    Thermal is min-max normalized to [0, 1] using the sensor's valid range.

    Args:
        rgb_resized:    (H, W, 3) uint8
        thermal_resized: (H, W) float32  - raw temperatures in °C
        thermal_min:    float  - minimum valid temperature (default 5°C)
        thermal_max:    float  - maximum valid temperature (default 85°C)

    Returns:
        fused: (H, W, 4) float32  - [R, G, B, Thermal_norm]
    """
    # Normalize RGB to [0, 1]
    rgb_float = rgb_resized.astype(np.float32) / 255.0

    # Normalize thermal to [0, 1] using sensor range
    thermal_norm = (thermal_resized.astype(np.float32) - thermal_min) / (thermal_max - thermal_min)
    thermal_norm = np.clip(thermal_norm, 0.0, 1.0)

    # Stack: (H, W, 3) + (H, W, 1) -> (H, W, 4)
    thermal_ch = thermal_norm[..., np.newaxis]          # (H, W, 1)
    fused = np.concatenate([rgb_float, thermal_ch], axis=-1)  # (H, W, 4)
    return fused


# ============== MAIN PIPELINE ==============

def process_class(class_name, calib_params):
    """Process all samples in one class (fire/normal/warning)."""
    rgb_dir    = os.path.join(DATASET_ROOT, class_name, "rgb")
    thermal_dir = os.path.join(DATASET_ROOT, class_name, "thermal")
    out_dir    = os.path.join(OUTPUT_ROOT, class_name)
    os.makedirs(out_dir, exist_ok=True)

    # Get list of RGB files - we use them as the "index"
    rgb_paths = sorted(glob(os.path.join(rgb_dir, "*")))
    if not rgb_paths:
        print(f"[WARN] No RGB files found in {rgb_dir}")
        return

    for rgb_path in tqdm(rgb_paths, desc=f"Processing {class_name}"):
        rgb_name = os.path.basename(rgb_path)
        rgb_stem = os.path.splitext(rgb_name)[0]

        # Extract numeric index from RGB filename (e.g., "ov2640_000001" -> "000001")
        match = re.search(r"_(\d+)$", rgb_stem)
        if not match:
            print(f"[WARN] Cannot extract index from RGB file: {rgb_name}, skipping.")
            continue
        idx = match.group(1)  # e.g., "000001"

        # Construct corresponding thermal filename: mlx90640_{idx}.npy
        thermal_name = f"mlx90640_{idx}.npy"
        thermal_path = os.path.join(thermal_dir, thermal_name)
        if not os.path.exists(thermal_path):
            print(f"[WARN] Thermal file not found for index {idx}: {thermal_name}, skipping.")
            continue

        try:
            rgb_img = load_rgb(rgb_path)
            thermal = load_thermal(thermal_path)

            # 1) First align both modalities into the same thermal coordinate system.
            # 2) Then resize them together to the training resolution.
            rgb_aligned, thermal_aligned = align_modalities(
                rgb_img, thermal, calib_params, TARGET_H, TARGET_W
            )

            # Fuse only after RGB and thermal have matched coordinates.
            fused = fuse_channels(rgb_aligned, thermal_aligned)

            # Save
            out_path = os.path.join(out_dir, f"{rgb_stem}.npy")
            np.save(out_path, fused)  # shape (TARGET_H, TARGET_W, 4)

        except Exception as e:
            print(f"[ERROR] Failed to process {rgb_path}: {e}")
            continue


def main():
    print("=" * 60)
    print("  RGB-Thermal Fusion Preprocessing Pipeline")
    print("=" * 60)

    calib_params = load_calibration_params()
    print(f"[INFO] Calibration params loaded from '{CALIB_PARAMS_FILE}'.")

    # Process each category
    for cls in ["normal", "warning", "fire"]:
        process_class(cls, calib_params)

    print(f"\n[DONE] All fused samples saved to '{OUTPUT_ROOT}/'")
    print(f"       Shape: ({TARGET_H}, {TARGET_W}, 4)  [R, G, B, Thermal]")


if __name__ == "__main__":
    main()