import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from preprocess import (
    CALIB_PARAMS_FILE,
    TARGET_H,
    TARGET_W,
    align_modalities,
    fuse_channels,
    load_calibration_params,
    load_rgb,
    load_thermal,
)


RGB_IMAGE_PATH = "calibration/ov2640_000000.bmp"
THERMAL_NPY_PATH = "calibration/mlx90640_000000.npy"
OUTPUT_PATH = "calibration/preprocess_fused_preview_000000.png"


def main():
    calib_params = load_calibration_params(CALIB_PARAMS_FILE)

    rgb_img = load_rgb(RGB_IMAGE_PATH)
    thermal = load_thermal(THERMAL_NPY_PATH)

    rgb_aligned, thermal_aligned = align_modalities(
        rgb_img,
        thermal,
        calib_params,
        TARGET_H,
        TARGET_W,
    )
    fused = fuse_channels(rgb_aligned, thermal_aligned)

    thermal_norm = fused[..., 3]

    print("[INFO] preprocess.py alignment/fusion test")
    print(f"[INFO] RGB input shape     : {rgb_img.shape}")
    print(f"[INFO] Thermal input shape : {thermal.shape}")
    print(f"[INFO] RGB aligned shape   : {rgb_aligned.shape}")
    print(f"[INFO] Thermal aligned shape: {thermal_aligned.shape}")
    print(f"[INFO] Fused shape         : {fused.shape}")
    print(f"[INFO] Fused dtype         : {fused.dtype}")
    print(f"[INFO] Thermal norm range  : [{thermal_norm.min():.4f}, {thermal_norm.max():.4f}]")
    print(f"[INFO] Fused saved?        : {os.path.abspath(OUTPUT_PATH)}")

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))

    axes[0, 0].imshow(rgb_img)
    axes[0, 0].set_title("Original RGB")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(rgb_aligned)
    axes[0, 1].set_title(f"Aligned RGB ({TARGET_H}x{TARGET_W})")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(thermal, cmap="inferno", aspect="auto")
    axes[0, 2].set_title("Original Thermal")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(thermal_aligned, cmap="inferno", aspect="auto")
    axes[1, 0].set_title(f"Aligned Thermal ({TARGET_H}x{TARGET_W})")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(fused[..., :3])
    axes[1, 1].set_title("Fused RGB Channels")
    axes[1, 1].axis("off")

    im = axes[1, 2].imshow(thermal_norm, cmap="inferno")
    axes[1, 2].set_title("Fused Thermal Channel")
    axes[1, 2].axis("off")
    fig.colorbar(im, ax=axes[1, 2], fraction=0.046, pad=0.04)

    plt.suptitle("preprocess.py 对齐融合效果测试", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
    print(f"[INFO] Preview saved to: {os.path.abspath(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()