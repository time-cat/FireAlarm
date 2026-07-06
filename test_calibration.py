"""
test_calibration.py
====================
测试新的标定方案：顺时针旋转90° + 热力图裁剪(Crop) + resize。
通过7个标定点优化裁剪参数，使 RGB 特征点与热力图特征点在
同一训练画布上的误差最小。

变换流程：
  1. RGB 图像顺时针旋转 90°
  2. 对热力图进行裁剪 (crop_x, crop_y, crop_w, crop_h)   ← 在 24×32 空间
  3. 将旋转后的 RGB resize 到训练画布
  4. 将热力图裁剪结果 resize 到同一训练画布
  5. 计算两者标定点投影误差
"""

import json
import numpy as np
from PIL import Image
import matplotlib
# 使用 Agg 后端，避免 Tk 窗口卡住；同时让脚本能够保存图片供查看
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from scipy.optimize import minimize
import os

# 设置中文字体（Windows 系统使用微软雅黑 / SimHei）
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
    # 如果没有找到，就保持默认，但axes.unicode_minus还是要设置
    plt.rcParams["axes.unicode_minus"] = False
    return None

_FONT_NAME = _setup_cn_font()
print(f"[INFO] matplotlib 使用字体: {_FONT_NAME}")

# ============== CONFIG ==============
RGB_DIR = "calibration/rgb"
THERMAL_DIR = "calibration/thermal"
CALIB_FILE = "calibration_points.json"
THERMAL_H, THERMAL_W = 24, 32  # 原始热力图尺寸
TARGET_H, TARGET_W = 64, 48      # 与 preprocess.py 保持一致的训练画布
RESULT_FIG = os.path.join("calibration", "test_calibration_result.png")
# ====================================

def load_calibration_points(path=CALIB_FILE):
    """加载标定点"""
    with open(path, "r") as f:
        calib = json.load(f)
    rgb_pts = np.array(calib["rgb_pts"], dtype=np.float32)
    thermal_pts = np.array(calib["thermal_pts"], dtype=np.float32)
    return rgb_pts, thermal_pts


def rotate_point_clockwise_90(pt, img_h, img_w):
    """
    将RGB图像顺时针旋转90°后，点坐标的变换。
    原图 (H, W) → 旋转后 (W, H)
    点 (x, y) → (H - 1 - y, x)   （顺时针旋转）
    """
    x, y = pt
    return np.array([img_h - 1 - y, x])


def transform_rgb_to_canvas(rgb_pts, img_h, img_w, output_shape=(TARGET_H, TARGET_W)):
    """将旋转后的 RGB 标定点映射到训练画布坐标系。"""
    out_h, out_w = output_shape
    rotated = np.array([rotate_point_clockwise_90(pt, img_h, img_w) for pt in rgb_pts])
    rotated_h, rotated_w = img_w, img_h
    tx = rotated[:, 0] * out_w / rotated_w
    ty = rotated[:, 1] * out_h / rotated_h
    return np.stack([tx, ty], axis=1)


def transform_thermal_to_canvas(thermal_pts, params, thermal_shape=(THERMAL_H, THERMAL_W),
                                output_shape=(TARGET_H, TARGET_W)):
    """将热力图标定点按裁剪 + resize 映射到训练画布坐标系。"""
    th_h, th_w = thermal_shape
    out_h, out_w = output_shape
    crop_x, crop_y, crop_w, crop_h = params

    pts = np.asarray(thermal_pts, dtype=np.float32)
    tx = (pts[:, 0] - crop_x) * out_w / crop_w
    ty = (pts[:, 1] - crop_y) * out_h / crop_h
    projected = np.stack([tx, ty], axis=1)

    return projected


def transform_rgb_to_thermal(rgb_pts, img_h, img_w, params, thermal_shape=(THERMAL_H, THERMAL_W),
                             output_shape=(TARGET_H, TARGET_W)):
    """
    将 RGB 点与热力图点都映射到同一训练画布。

    Args:
        rgb_pts: (N, 2) RGB图像中的点坐标
        img_h, img_w: RGB图像尺寸
        params: [crop_x, crop_y, crop_w, crop_h]
            crop 参数在热力图原始空间 (24×32)
        thermal_shape: 热力图原始尺寸 (H, W)
        output_shape: 训练画布尺寸 (H, W)

    Returns:
        projected_pts: (N, 2) 映射到同一训练画布后的 RGB 点坐标
    """
    _ = thermal_shape
    _ = params
    return transform_rgb_to_canvas(rgb_pts, img_h, img_w, output_shape=output_shape)


def compute_loss(params, rgb_pts, thermal_pts, img_h, img_w):
    """
    计算所有标定点的均方根误差(RMSE)。

    Args:
        params: [crop_x, crop_y, crop_w, crop_h]
    """
    # 约束：裁剪区域必须在热力图范围内
    th_h, th_w = THERMAL_H, THERMAL_W
    crop_x, crop_y, crop_w, crop_h = params

    # 惩罚项：裁剪区域超出热力图边界
    penalty = 0.0
    if crop_x < 0:
        penalty += 1000 * (crop_x ** 2)
    if crop_y < 0:
        penalty += 1000 * (crop_y ** 2)
    if crop_x + crop_w > th_w:
        penalty += 1000 * ((crop_x + crop_w - th_w) ** 2)
    if crop_y + crop_h > th_h:
        penalty += 1000 * ((crop_y + crop_h - th_h) ** 2)
    if crop_w <= 1 or crop_h <= 1:
        penalty += 10000 * (max(1 - crop_w, 0) ** 2 + max(1 - crop_h, 0) ** 2)

    rgb_projected = transform_rgb_to_thermal(rgb_pts, img_h, img_w, params)
    thermal_projected = transform_thermal_to_canvas(thermal_pts, params)
    errors = rgb_projected - thermal_projected
    rmse = np.sqrt(np.mean(errors[:, 0] ** 2 + errors[:, 1] ** 2))
    return rmse + penalty


def optimize_params(rgb_pts, thermal_pts, img_h=240, img_w=240):
    """
    使用优化方法求解最佳的变换参数。

    初始值猜测：
    - crop_x, crop_y: 从标定点中估计热力图区域的位置
    - crop_w, crop_h: 热力图的大部分区域
    """
    # 初始猜测：根据热力图标定点覆盖范围构造裁剪框
    init_crop_x = float(np.min(thermal_pts[:, 0]))
    init_crop_y = float(np.min(thermal_pts[:, 1]))
    init_crop_w = float(np.max(thermal_pts[:, 0]) - np.min(thermal_pts[:, 0]) + 4)
    init_crop_h = float(np.max(thermal_pts[:, 1]) - np.min(thermal_pts[:, 1]) + 4)

    # 确保裁剪区域不超出边界
    init_crop_x = max(0, min(init_crop_x, THERMAL_W - 2))
    init_crop_y = max(0, min(init_crop_y, THERMAL_H - 2))
    init_crop_w = max(2, min(init_crop_w, THERMAL_W - init_crop_x))
    init_crop_h = max(2, min(init_crop_h, THERMAL_H - init_crop_y))

    x0 = np.array([init_crop_x, init_crop_y, init_crop_w, init_crop_h])

    print(f"初始参数: crop=({init_crop_x:.1f}, {init_crop_y:.1f}, {init_crop_w:.1f}, {init_crop_h:.1f}), "
          f"canvas=({TARGET_H}×{TARGET_W})")

    # 定义边界
    bounds = [
        (0, THERMAL_W - 1),           # crop_x
        (0, THERMAL_H - 1),           # crop_y
        (2, THERMAL_W),               # crop_w
        (2, THERMAL_H),               # crop_h
    ]

    result = minimize(
        compute_loss, x0,
        args=(rgb_pts, thermal_pts, img_h, img_w),
        method='L-BFGS-B',
        bounds=bounds,
        options={'maxiter': 5000, 'ftol': 1e-12, 'gtol': 1e-8}
    )

    print(f"优化结果: success={result.success}, loss={result.fun:.6f}")
    print(f"最终参数: crop=({result.x[0]:.2f}, {result.x[1]:.2f}, {result.x[2]:.2f}, {result.x[3]:.2f}), "
          f"canvas=({TARGET_H}×{TARGET_W})")

    return result.x


def visualize_calibration(rgb_pts, thermal_pts, params, img_h=240, img_w=240):
    """
    可视化标定效果：
    1. 原始RGB图 + 标定点
    2. 旋转后的RGB图 + 投影到训练画布的点
    3. 热力图 + 裁剪框
    """
    crop_x, crop_y, crop_w, crop_h = params

    # 加载一张示例RGB图
    rgb_path = os.path.join(RGB_DIR, "ov2640_000001.bmp")
    rgb_img = np.array(Image.open(rgb_path))

    # 加载热力图
    thermal_path = os.path.join(THERMAL_DIR, "mlx90640_000001.npy")
    thermal_data = np.load(thermal_path)

    # 旋转RGB 90°顺时针
    rgb_rotated = np.rot90(rgb_img, k=-1)  # 顺时针旋转90°

    # 投影 RGB / Thermal 标定点到同一训练画布
    projected_rgb = transform_rgb_to_thermal(rgb_pts, img_h, img_w, params)
    projected_thermal = transform_thermal_to_canvas(thermal_pts, params)
    thermal_pts_np = np.array(thermal_pts)

    # 计算误差
    errors = projected_rgb - projected_thermal
    rmse = np.sqrt(np.mean(errors[:, 0] ** 2 + errors[:, 1] ** 2))
    max_err = np.max(np.sqrt(errors[:, 0] ** 2 + errors[:, 1] ** 2))

    # 打印每个点的误差
    print(f"\n单点误差 (像素):")
    for i, (proj, gt, err) in enumerate(zip(projected_rgb, projected_thermal, errors)):
        dist = np.sqrt(err[0] ** 2 + err[1] ** 2)
        print(f"  点{i+1}: RGB({proj[0]:.2f}, {proj[1]:.2f}) ↔ Thermal({gt[0]:.2f}, {gt[1]:.2f}) 误差={dist:.3f}")
    print(f"RMSE: {rmse:.4f}, Max Error: {max_err:.4f}")

    # ===== 可视化 =====
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. 原始RGB + 标定点
    ax = axes[0, 0]
    ax.imshow(rgb_img)
    ax.scatter(rgb_pts[:, 0], rgb_pts[:, 1], c='red', s=60, marker='o', label='标定点')
    for i, pt in enumerate(rgb_pts):
        ax.annotate(f'{i+1}', (pt[0], pt[1]), fontsize=10, color='yellow',
                    ha='center', va='bottom', fontweight='bold')
    ax.set_title(f'原始RGB (240×240) + 标定点', fontsize=12)
    ax.axis('on')
    ax.legend()

    # 2. 旋转后的RGB + 标定点
    ax = axes[0, 1]
    ax.imshow(rgb_rotated)
    rotated_pts = np.array([rotate_point_clockwise_90(pt, img_h, img_w) for pt in rgb_pts])
    ax.scatter(rotated_pts[:, 0], rotated_pts[:, 1], c='green', s=60, marker='o', label='旋转后')
    for i, pt in enumerate(rotated_pts):
        ax.annotate(f'{i+1}', (pt[0], pt[1]), fontsize=10, color='yellow',
                    ha='center', va='bottom', fontweight='bold')
    ax.set_title('顺时针旋转90°后的RGB', fontsize=12)
    ax.axis('on')
    ax.legend()

    # 3. 热力图可视化（裁剪框 + 原始标定点）
    ax = axes[0, 2]
    ax.imshow(thermal_data, cmap='inferno', aspect='auto')
    rect = Rectangle((crop_x - 0.5, crop_y - 0.5), crop_w, crop_h,
                     linewidth=2, edgecolor='cyan', facecolor='none', linestyle='--', label='裁剪区域')
    ax.add_patch(rect)
    ax.scatter(thermal_pts_np[:, 0], thermal_pts_np[:, 1], c='red', s=100, marker='*', label='热力图点', zorder=5)
    ax.set_title(f'热力图 ({THERMAL_H}×{THERMAL_W}) + 裁剪框', fontsize=12)
    ax.set_xlabel(f'RMSE={rmse:.3f}, MaxErr={max_err:.3f}')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. 训练画布上的点对齐结果
    ax = axes[1, 0]
    canvas = np.zeros((TARGET_H, TARGET_W), dtype=np.float32)
    ax.imshow(canvas, cmap='gray', alpha=0.25, aspect='auto')
    ax.scatter(projected_rgb[:, 0], projected_rgb[:, 1], c='deepskyblue', s=70, marker='o', label='RGB 投影')
    ax.scatter(projected_thermal[:, 0], projected_thermal[:, 1], c='orange', s=70, marker='x', label='Thermal 投影')
    for i, pt in enumerate(projected_rgb):
        ax.annotate(f'{i+1}', (pt[0], pt[1]), fontsize=9, color='deepskyblue',
                    ha='center', va='bottom', fontweight='bold')
    for i, pt in enumerate(projected_thermal):
        ax.annotate(f'{i+1}', (pt[0], pt[1]), fontsize=9, color='orange',
                    ha='center', va='bottom', fontweight='bold')
    for i, (proj, gt) in enumerate(zip(projected_rgb, projected_thermal)):
        ax.arrow(gt[0], gt[1], proj[0] - gt[0], proj[1] - gt[1],
                 head_width=0.3, head_length=0.3, fc='red', ec='red', alpha=0.7)
    ax.set_title(f'训练画布 ({TARGET_H}×{TARGET_W}) 上的对齐结果', fontsize=11)
    ax.set_xlim(-1, TARGET_W)
    ax.set_ylim(TARGET_H, -1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 5. 参数详情
    ax = axes[1, 1]
    ax.axis('off')
    info_text = (
        "优化参数结果:\n"
        f"  crop_x  = {crop_x:.2f}\n"
        f"  crop_y  = {crop_y:.2f}\n"
        f"  crop_w  = {crop_w:.2f}\n"
        f"  crop_h  = {crop_h:.2f}\n"
        f"  canvas  = {TARGET_H}×{TARGET_W}\n\n"
        f"误差统计:\n"
        f"  RMSE     = {rmse:.4f} px\n"
        f"  MaxError = {max_err:.4f} px\n"
        f"  点数     = {len(rgb_pts)}"
    )
    ax.text(0.1, 0.9, info_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', fontfamily=_FONT_NAME or 'sans-serif',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.8))

    # 6. 误差直方图
    ax = axes[1, 2]
    distances = np.sqrt(np.sum(errors ** 2, axis=1))
    ax.bar(range(len(distances)), distances, color='steelblue', alpha=0.7)
    ax.axhline(y=rmse, color='red', linestyle='--', label=f'RMSE={rmse:.3f}')
    ax.set_xlabel('标定点编号')
    ax.set_ylabel('误差 (像素)')
    ax.set_title('各点误差分布')
    ax.set_xticks(range(len(distances)))
    ax.set_xticklabels([f'{i+1}' for i in range(len(distances))])
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.suptitle('标定效果评估 — 顺时针旋转90° + 热力图裁剪 + resize', fontsize=16, fontweight='bold')
    plt.tight_layout()
    os.makedirs(os.path.dirname(RESULT_FIG), exist_ok=True)
    plt.savefig(RESULT_FIG, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"[INFO] 可视化结果已保存到: {RESULT_FIG}")

    return rmse, max_err


def main():
    print("=" * 70)
    print("  标定优化测试 — 顺时针旋转90° + 热力图裁剪(Crop) + resize")
    print("=" * 70)

    # 加载标定点
    rgb_pts, thermal_pts = load_calibration_points()
    print(f"\n标定点数: {len(rgb_pts)}")
    print(f"RGB点: {rgb_pts.tolist()}")
    print(f"热力图点: {thermal_pts.tolist()}")

    # 优化参数
    print("\n[1/3] 正在优化裁剪参数...")
    best_params = optimize_params(rgb_pts, thermal_pts, img_h=240, img_w=240)

    # 打印最优参数
    print("\n[2/3] 最优参数:")
    param_names = ['crop_x', 'crop_y', 'crop_w', 'crop_h']
    for name, val in zip(param_names, best_params):
        print(f"  {name:10s} = {val:.4f}")

    # 可视化
    print("\n[3/3] 生成可视化...")
    rmse, max_err = visualize_calibration(rgb_pts, thermal_pts, best_params)

    print(f"\n{'=' * 70}")
    print(f"  最终效果: RMSE = {rmse:.4f} 像素, MaxError = {max_err:.4f} 像素")
    print(f"{'=' * 70}")

    # 保存最优参数 (可选)
    output_params = {
        "method": "rotate90_crop",
        "params": {
            "crop_x": float(best_params[0]),
            "crop_y": float(best_params[1]),
            "crop_w": float(best_params[2]),
            "crop_h": float(best_params[3]),
        },
        "rmse": float(rmse),
        "max_error": float(max_err),
        "output_shape": {
            "height": TARGET_H,
            "width": TARGET_W,
        },
    }
    with open("calibration_params.json", "w", encoding="utf-8") as f:
        json.dump(output_params, f, indent=2)
    print(f"\n参数已保存到 calibration_params.json")


if __name__ == "__main__":
    main()