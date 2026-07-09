import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec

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


def configure_matplotlib_fonts():
    """尽量保证中文论文环境下的字体可用。"""
    preferred_fonts = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "PingFang SC",
        "WenQuanYi Micro Hei",
        "Arial Unicode MS",
    ]

    available_fonts = {f.name for f in font_manager.fontManager.ttflist}
    chosen_font = next((font for font in preferred_fonts if font in available_fonts), None)

    if chosen_font is not None:
        plt.rcParams["font.sans-serif"] = [chosen_font] + preferred_fonts
    else:
        plt.rcParams["font.sans-serif"] = preferred_fonts

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"


def format_axis(ax, title, label, show_ticks=False):
    ax.set_title(title, fontsize=13, fontweight="bold", pad=8)
    ax.text(
        0.02,
        0.96,
        label,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=12,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="black", alpha=0.55, linewidth=0),
    )
    if show_ticks:
        ax.tick_params(labelsize=10)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#444444")
        spine.set_linewidth(0.8)


def main():
    configure_matplotlib_fonts()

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

    fig = plt.figure(figsize=(18, 10), constrained_layout=False)
    gs = GridSpec(
        2,
        4,
        figure=fig,
        width_ratios=[1, 1, 1, 0.05],
        wspace=0.08,
        hspace=0.18,
    )

    ax_rgb = fig.add_subplot(gs[0, 0])
    ax_rgb_aligned = fig.add_subplot(gs[0, 1])
    ax_thermal = fig.add_subplot(gs[0, 2])
    ax_thermal_aligned = fig.add_subplot(gs[1, 0])
    ax_fused_rgb = fig.add_subplot(gs[1, 1])
    ax_fused_thermal = fig.add_subplot(gs[1, 2])
    cax = fig.add_subplot(gs[:, 3])

    ax_rgb.imshow(rgb_img, interpolation="nearest")
    format_axis(ax_rgb, "原始 RGB 图像", "A")

    ax_rgb_aligned.imshow(rgb_aligned, interpolation="nearest")
    format_axis(ax_rgb_aligned, f"对齐后的 RGB（{TARGET_H}×{TARGET_W}）", "B")

    thermal_im = ax_thermal.imshow(
        thermal,
        cmap="inferno",
        aspect="auto",
        interpolation="bilinear",
    )
    format_axis(ax_thermal, "原始热红外图像", "C")

    ax_thermal_aligned.imshow(
        thermal_aligned,
        cmap="inferno",
        interpolation="bilinear",
    )
    format_axis(ax_thermal_aligned, f"对齐后的热红外图像（{TARGET_H}×{TARGET_W}）", "D")

    ax_fused_rgb.imshow(fused[..., :3], interpolation="nearest")
    format_axis(ax_fused_rgb, "融合后的 RGB 通道", "E")

    fused_im = ax_fused_thermal.imshow(
        thermal_norm,
        cmap="inferno",
        interpolation="bilinear",
        vmin=0.0,
        vmax=1.0,
    )
    format_axis(ax_fused_thermal, "融合后的热信息通道", "F")

    cbar = fig.colorbar(fused_im, cax=cax)
    cbar.set_label("归一化热强度", fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    fig.suptitle("预处理对齐与融合效果展示", fontsize=19, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.02,
        "上排：原始输入与对齐结果；下排：融合结果与热信息可视化",
        ha="center",
        va="center",
        fontsize=12,
    )
    fig.savefig(OUTPUT_PATH, dpi=300, bbox_inches="tight", pad_inches=0.12)
    print(f"[INFO] Preview saved to: {os.path.abspath(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()