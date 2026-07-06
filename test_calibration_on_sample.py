import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib import font_manager
from matplotlib.patches import Rectangle


THERMAL_H, THERMAL_W = 24, 32
RGB_IMAGE_PATH = "calibration/ov2640_000000.bmp"
THERMAL_NPY_PATH = "calibration/mlx90640_000000.npy"
THERMAL_PNG_PATH = "calibration/mlx90640_000000.png"
CALIB_POINTS_PATH = "calibration_points.json"
CALIB_PARAMS_PATH = "calibration_params.json"
OUTPUT_PATH = "calibration/test_result_000000.png"


def _setup_cn_font():
    candidates = [
        "Microsoft YaHei", "SimHei", "SimSun", "KaiTi",
        "DejaVu Sans", "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    plt.rcParams["axes.unicode_minus"] = False
    return None


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def rotate_point_clockwise_90(pt, img_h, img_w):
    x, y = pt
    return np.array([img_h - 1 - y, x], dtype=np.float32)


def transform_rgb_to_thermal(rgb_pts, img_h, img_w, params, thermal_shape=(24, 32)):
    crop_x, crop_y, crop_w, crop_h, sx, sy = params
    rotated = np.array([rotate_point_clockwise_90(pt, img_h, img_w) for pt in rgb_pts], dtype=np.float32)
    rotated_h, rotated_w = img_w, img_h

    tx = crop_x + rotated[:, 0] * crop_w / rotated_w * sx
    ty = crop_y + rotated[:, 1] * crop_h / rotated_h * sy
    return np.stack([tx, ty], axis=1)


def thermal_to_rgb_bbox(params, img_h, img_w):
    crop_x, crop_y, crop_w, crop_h, sx, sy = params
    rotated_h, rotated_w = img_w, img_h

    rx0 = (0 - crop_x) * rotated_w / (crop_w * sx)
    rx1 = (THERMAL_W - crop_x) * rotated_w / (crop_w * sx)
    ry0 = (0 - crop_y) * rotated_h / (crop_h * sy)
    ry1 = (THERMAL_H - crop_y) * rotated_h / (crop_h * sy)

    rx_min = max(0.0, min(rx0, rx1))
    rx_max = min(float(rotated_w), max(rx0, rx1))
    ry_min = max(0.0, min(ry0, ry1))
    ry_max = min(float(rotated_h), max(ry0, ry1))

    return rx_min, ry_min, rx_max - rx_min, ry_max - ry_min


def main():
    font_name = _setup_cn_font()
    print(f"[INFO] matplotlib 使用字体: {font_name}")

    calib_points = load_json(CALIB_POINTS_PATH)
    calib_params = load_json(CALIB_PARAMS_PATH)

    rgb_pts = np.array(calib_points["rgb_pts"], dtype=np.float32)
    thermal_pts = np.array(calib_points["thermal_pts"], dtype=np.float32)

    p = calib_params["params"]
    params = np.array([
        p["crop_x"], p["crop_y"], p["crop_w"], p["crop_h"], p["scale_x"], p["scale_y"]
    ], dtype=np.float32)

    rgb_img = np.array(Image.open(RGB_IMAGE_PATH).convert("RGB"))
    thermal_npy = np.load(THERMAL_NPY_PATH)
    thermal_png = np.array(Image.open(THERMAL_PNG_PATH))

    img_h, img_w = rgb_img.shape[:2]
    rgb_rotated = np.rot90(rgb_img, k=-1)
    rotated_pts = np.array([rotate_point_clockwise_90(pt, img_h, img_w) for pt in rgb_pts], dtype=np.float32)
    projected_pts = transform_rgb_to_thermal(rgb_pts, img_h, img_w, params)

    errors = projected_pts - thermal_pts
    distances = np.sqrt(np.sum(errors ** 2, axis=1))
    rmse = float(np.sqrt(np.mean(np.sum(errors ** 2, axis=1))))
    max_err = float(np.max(distances))

    print("\n[INFO] 使用 calibration_params.json 中现有参数测试")
    print(json.dumps(calib_params, ensure_ascii=False, indent=2))
    print("\n[INFO] 标定点投影误差:")
    for i, (proj, gt, dist) in enumerate(zip(projected_pts, thermal_pts, distances), start=1):
        print(
            f"  点{i}: 投影({proj[0]:.2f}, {proj[1]:.2f}) -> 真值({gt[0]:.2f}, {gt[1]:.2f}), 误差={dist:.3f}px"
        )
    print(f"\n[INFO] RMSE={rmse:.4f}px, MaxError={max_err:.4f}px")

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    ax = axes[0, 0]
    ax.imshow(rgb_img)
    ax.scatter(rgb_pts[:, 0], rgb_pts[:, 1], c="red", s=60, label="标定点")
    for i, pt in enumerate(rgb_pts, start=1):
        ax.annotate(str(i), (pt[0], pt[1]), color="yellow", fontsize=10, ha="center", va="bottom")
    ax.set_title("原始 RGB 图 + 标定点")
    ax.legend()

    ax = axes[0, 1]
    ax.imshow(rgb_rotated)
    ax.scatter(rotated_pts[:, 0], rotated_pts[:, 1], c="cyan", s=60, label="旋转后标定点")
    rx, ry, rw, rh = thermal_to_rgb_bbox(params, img_h, img_w)
    rect_rot = Rectangle((rx, ry), rw, rh, linewidth=2, edgecolor="lime", facecolor="none", linestyle="--", label="热成像覆盖区域")
    ax.add_patch(rect_rot)
    for i, pt in enumerate(rotated_pts, start=1):
        ax.annotate(str(i), (pt[0], pt[1]), color="yellow", fontsize=10, ha="center", va="bottom")
    ax.set_title("顺时针旋转 90° 后的 RGB")
    ax.legend()

    ax = axes[0, 2]
    ax.imshow(thermal_npy, cmap="inferno", aspect="auto")
    crop_x, crop_y, crop_w, crop_h, sx, sy = params
    rect = Rectangle((crop_x - 0.5, crop_y - 0.5), crop_w, crop_h,
                     linewidth=2, edgecolor="cyan", facecolor="none", linestyle="--", label="裁剪区域")
    ax.add_patch(rect)
    ax.scatter(thermal_pts[:, 0], thermal_pts[:, 1], c="red", s=90, marker="*", label="真值点", zorder=5)
    ax.scatter(projected_pts[:, 0], projected_pts[:, 1], c="blue", s=70, marker="o", label="投影点", zorder=4)
    for i, pt in enumerate(projected_pts, start=1):
        ax.annotate(str(i), (pt[0], pt[1]), color="white", fontsize=10, ha="center", va="bottom")
    ax.set_title(f"热力图空间投影对比\nRMSE={rmse:.3f}px  MaxErr={max_err:.3f}px")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.imshow(thermal_png)
    ax.set_title("原始热成像 PNG")
    ax.axis("off")

    ax = axes[1, 1]
    ax.imshow(np.zeros((THERMAL_H, THERMAL_W)), cmap="gray", alpha=0.2, aspect="auto")
    for i, (proj, gt) in enumerate(zip(projected_pts, thermal_pts), start=1):
        ax.arrow(gt[0], gt[1], proj[0] - gt[0], proj[1] - gt[1],
                 head_width=0.3, head_length=0.3, fc="red", ec="red", alpha=0.7)
        ax.scatter(gt[0], gt[1], c="green", s=40, marker="x")
        ax.annotate(str(i), (gt[0], gt[1]), color="green", fontsize=9, ha="center", va="bottom")
    ax.set_xlim(-1, THERMAL_W)
    ax.set_ylim(THERMAL_H, -1)
    ax.grid(True, alpha=0.3)
    ax.set_title("误差向量图")

    ax = axes[1, 2]
    ax.axis("off")
    info_text = (
        "参数详情:\n"
        f"method   = {calib_params['method']}\n"
        f"crop_x   = {crop_x:.4f}\n"
        f"crop_y   = {crop_y:.4f}\n"
        f"crop_w   = {crop_w:.4f}\n"
        f"crop_h   = {crop_h:.4f}\n"
        f"scale_x  = {sx:.4f}\n"
        f"scale_y  = {sy:.4f}\n\n"
        f"json rmse= {calib_params['rmse']:.4f}\n"
        f"json max = {calib_params['max_error']:.4f}\n"
        f"test rmse= {rmse:.4f}\n"
        f"test max = {max_err:.4f}"
    )
    ax.text(
        0.05, 0.95, info_text, transform=ax.transAxes, fontsize=12,
        verticalalignment="top", fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", alpha=0.85)
    )

    plt.suptitle("现有标定参数在 000000 图片组上的测试结果", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=180, bbox_inches="tight")
    print(f"\n[INFO] 可视化结果已保存到: {os.path.abspath(OUTPUT_PATH)}")


if __name__ == "__main__":
    main()