"""
preprocess.py
=============
Offline preprocessing pipeline for RGB + Thermal fusion dataset.

Steps:
  1. Load raw RGB images (e.g., OV2640, 320×240) and thermal arrays (MLX90640, 32×24).
  2. Manually calibrate using a set of corresponding points → compute Homography matrix.
  3. Crop & warp the RGB image to match the field-of-view of the thermal sensor.
  4. Resize both modalities to a common small size (e.g., 64×48).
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

# Calibration file (JSON) — stores corresponding points for Homography.
# If missing, the script will create a template for you to fill in manually.
CALIB_FILE = "calibration_points.json"

# ============== CALIBRATION ==============

def load_or_create_calibration():
    """
    Load existing calibration points from CALIB_FILE.
    If the file does not exist, create a template and exit.
    """
    if not os.path.exists(CALIB_FILE):
        # Template — user should fill in at least 4 pairs of corresponding points.
        # Format: { "rgb_pts": [[x1,y1],[x2,y2],...], "thermal_pts": [[x1,y1],[x2,y2],...] }
        template = {
            "rgb_pts": [
                [100, 80],
                [220, 80],
                [100, 180],
                [220, 180]
            ],
            "thermal_pts": [
                [4, 4],
                [27, 4],
                [4, 19],
                [27, 19]
            ]
        }
        with open(CALIB_FILE, "w") as f:
            json.dump(template, f, indent=2)
        print(f"[INFO] Calibration template created at '{CALIB_FILE}'.")
        print("[INFO] Please manually annotate corresponding points (at least 4 pairs),")
        print("       then re-run this script.")
        print("  - rgb_pts:   pixel coordinates in the RGB image.")
        print("  - thermal_pts: pixel coordinates in the 32x24 thermal grid.")
        exit(0)

    with open(CALIB_FILE, "r") as f:
        calib = json.load(f)

    rgb_pts    = np.array(calib["rgb_pts"], dtype=np.float32)
    thermal_pts = np.array(calib["thermal_pts"], dtype=np.float32)
    return rgb_pts, thermal_pts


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


# ============== CROP & ALIGN ==============

def crop_align_rgb(rgb_img, rgb_pts, thermal_pts, output_h, output_w, thermal_shape=(24, 32)):
    """
    Use perspective transform (Homography) to crop the RGB image
    directly to the target output size, avoiding a two-step
    downsample-then-upsample pipeline.

    The thermal points (in 24x32 space) are scaled up to the output
    resolution, so the homography maps RGB → output resolution directly.

    Args:
        rgb_img:       (H_rgb, W_rgb, 3) uint8
        rgb_pts:       (N, 2) float32  - manually labelled points in RGB space
        thermal_pts:   (N, 2) float32  - corresponding points in thermal space (24×32 grid)
        output_h:      int  - desired output height (e.g., 64)
        output_w:      int  - desired output width  (e.g., 48)
        thermal_shape: (H_th, W_th) - original thermal grid size

    Returns:
        warped_rgb: (output_h, output_w, 3) uint8  - RGB image aligned and scaled
    """
    H_th, W_th = thermal_shape

    # Scale thermal points from (24, 32) to (output_h, output_w)
    scale_x = output_w / W_th
    scale_y = output_h / H_th
    thermal_pts_scaled = thermal_pts * [scale_x, scale_y]  # element-wise scaling

    # Compute homography from RGB -> output resolution
    H_matrix, _ = cv2.findHomography(rgb_pts, thermal_pts_scaled)

    if H_matrix is None:
        # Fallback: if Homography fails (e.g., collinear points), use affine transform
        print("[WARN] Homography computation failed, falling back to Affine transform.")
        H_matrix, _ = cv2.getAffineTransform(rgb_pts[:3], thermal_pts_scaled[:3])
        warped = cv2.warpAffine(rgb_img, H_matrix, (output_w, output_h), flags=cv2.INTER_LINEAR)
    else:
        warped = cv2.warpPerspective(rgb_img, H_matrix, (output_w, output_h), flags=cv2.INTER_LINEAR)

    return warped


# ============== RESIZE ==============

def resize_image(img, target_h, target_w):
    """Resize image to (target_h, target_w) using INTER_AREA for downsampling."""
    return cv2.resize(img, (target_w, target_h), interpolation=cv2.INTER_AREA)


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

def process_class(class_name, rgb_pts, thermal_pts):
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
            # 1. Load
            rgb_img  = load_rgb(rgb_path)
            thermal  = load_thermal(thermal_path)

            # 2. Crop & align RGB directly to target output size
            #    (avoids a costly downsample-then-upsample pipeline)
            rgb_resized = crop_align_rgb(rgb_img, rgb_pts, thermal_pts,
                                         TARGET_H, TARGET_W)

            # 3. Resize thermal to target size (only one interpolation step)
            thermal_resized = resize_image(thermal, TARGET_H, TARGET_W)

            # 4. Fuse -> (H, W, 4)
            #    fuse_channels handles both RGB normalization (/255) and
            #    thermal min-max normalization (5–85°C → [0,1]) internally.
            fused = fuse_channels(rgb_resized, thermal_resized)

            # 5. Save
            out_path = os.path.join(out_dir, f"{rgb_stem}.npy")
            np.save(out_path, fused)  # shape (TARGET_H, TARGET_W, 4)

        except Exception as e:
            print(f"[ERROR] Failed to process {rgb_path}: {e}")
            continue


def main():
    print("=" * 60)
    print("  RGB-Thermal Fusion Preprocessing Pipeline")
    print("=" * 60)

    # Load or create calibration points
    rgb_pts, thermal_pts = load_or_create_calibration()
    print(f"[INFO] Calibration loaded: {len(rgb_pts)} point pairs.")

    # Process each category
    for cls in ["normal", "warning", "fire"]:
        process_class(cls, rgb_pts, thermal_pts)

    print(f"\n[DONE] All fused samples saved to '{OUTPUT_ROOT}/'")
    print(f"       Shape: ({TARGET_H}, {TARGET_W}, 4)  [R, G, B, Thermal]")


if __name__ == "__main__":
    main()