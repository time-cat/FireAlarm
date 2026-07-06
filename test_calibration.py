"""
test_calibration.py
====================
测试新的标定方案：顺时针旋转90° + 裁剪(Crop) + 缩放(Scale)
通过7个标定点优化参数，使RGB特征点投影到热力图空间的误差最小。

变换流程：
  1. RGB图像顺时针旋转90°
  2. 对热力图进行裁剪 (crop_x, crop_y, crop_w, crop_h)   ← 在24×32空间
  3. 将旋转后的RGB缩放到裁剪后的热力图尺寸
  4. 计算RGB点投影到热力图空间后的误差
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


def transform_rgb_to_thermal(rgb_pts, img_h, img_w, params, thermal_shape=(24, 32)):
    """
    将RGB点通过变换映射到热力图空间。

    Args:
        rgb_pts: (N, 2) RGB图像中的点坐标
        img_h, img_w: RGB图像尺寸
        params: [crop_x, crop_y, crop_w, crop_h, scale_x, scale_y]
            其中 crop_x, crop_y, crop_w, crop_h 在热力图空间 (24×32)
            scale_x, scale_y 是旋转后RGB缩放到裁剪热力图区域的缩放因子
        thermal_shape: 热力图原始尺寸 (H, W)

    Returns:
        projected_pts: (N, 2) 映射到热力图空间的点坐标
    """
    th_h, th_w = thermal_shape
    crop_x, crop_y, crop_w, crop_h, sx, sy = params

    # 1. 将RGB点旋转90°顺时针
    rotated = np.array([rotate_point_clockwise_90(pt, img_h, img_w) for pt in rgb_pts])

    # 2. 旋转后的RGB坐标范围: [0, img_w-1] × [0, img_h-1] (因为旋转后宽高互换)
    #    RGB宽高均为240，所以旋转后还是240×240
    rotated_h, rotated_w = img_w, img_h  # 旋转后尺寸

    # 3. 缩放旋转后的RGB坐标到裁剪热力图区域
    #    旋转后的RGB点 (rx, ry) → 热力图空间 (tx, ty)
    #    tx = crop_x + rx * crop_w / rotated_w * sx
    #    ty = crop_y + ry * crop_h / rotated_h * sy
    tx = crop_x + rotated[:, 0] * crop_w / rotated_w * sx
    ty = crop_y + rotated[:, 1] * crop_h / rotated_h * sy
    projected = np.stack([tx, ty], axis=1)

    return projected


def compute_loss(params, rgb_pts, thermal_pts, img_h, img_w):
    """
    计算所有标定点的均方根误差(RMSE)。

    Args:
        params: [crop_x, crop_y, crop_w, crop_h, sx, sy]
    """
    # 约束：裁剪区域必须在热力图范围内
    th_h, th_w = THERMAL_H, THERMAL_W
    crop_x, crop_y, crop_w, crop_h, sx, sy = params

    # 惩罚项：裁剪区域超出热力图边界
    penalty = 0.0
    # crop_x + crop_w 不能超过 th_w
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

    # 缩放因子合理范围
    if sx <= 0 or sx > 5:
        penalty += 1000 * (max(0, -sx) ** 2 + max(0, sx - 5) ** 2)
    if sy <= 0 or sy > 5:
        penalty += 1000 * (max(0, -sy) ** 2 + max(0, sy - 5) ** 2)

    projected = transform_rgb_to_thermal(rgb_pts, img_h, img_w, params)
    errors = projected - thermal_pts
    rmse = np.sqrt(np.mean(errors[:, 0] ** 2 + errors[:, 1] ** 2))
    return rmse + penalty


def optimize_params(rgb_pts, thermal_pts, img_h=240, img_w=240):
    """
    使用优化方法求解最佳的变换参数。

    初始值猜测：
    - crop_x, crop_y: 从标定点中估计热力图区域的位置
    - crop_w, crop_h: 热力图的大部分区域
    - sx, sy: 1.0
    """
    # 初始猜测：裁剪热力图中心区域
    init_crop_x = float(np.min(thermal_pts[:, 0]))
    init_crop_y = float(np.min(thermal_pts[:, 1]))
    init_crop_w = float(np.max(thermal_pts[:, 0]) - np.min(thermal_pts[:, 0]) + 4)
    init_crop_h = float(np.max(thermal_pts[:, 1]) - np.min(thermal_pts[:, 1]) + 4)

    # 确保裁剪区域不超出边界
    init_crop_x = max(0, min(init_crop_x, THERMAL_W - 2))
    init_crop_y = max(0, min(init_crop_y, THERMAL_H - 2))
    init_crop_w = max(2, min(init_crop_w, THERMAL_W - init_crop_x))
    init_crop_h = max(2, min(init_crop_h, THERMAL_H - init_crop_y))

    init_sx = 1.0
    init_sy = 1.0

    x0 = np.array([init_crop_x, init_crop_y, init_crop_w, init_crop_h, init_sx, init_sy])

    print(f"初始参数: crop=({init_crop_x:.1f}, {init_crop_y:.1f}, {init_crop_w:.1f}, {init_crop_h:.1f}), "
          f"scale=({init_sx:.3f}, {init_sy:.3f})")

    # 定义边界
    bounds = [
        (0, THERMAL_W - 1),           # crop_x
        (0, THERMAL_H - 1),           # crop_y
        (2, THERMAL_W),               # crop_w
        (2, THERMAL_H),               # crop_h
        (0.1, 5.0),                   # sx
        (0.1, 5.0),                   # sy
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
          f"scale=({result.x[4]:.4f}, {result.x[5]:.4f})")

    return result.x


def visualize_calibration(rgb_pts, thermal_pts, params, img_h=240, img_w=240):
    """
    可视化标定效果：
    1. 原始RGB图 + 标定点
    2. 旋转后的RGB图 + 变换后的投影点
    3. 热力图 + 目标点(红色)和投影点(蓝色)
    """
    crop_x, crop_y, crop_w, crop_h, sx, sy = params

    # 加载一张示例RGB图
    rgb_path = os.path.join(RGB_DIR, "ov2640_000001.bmp")
    rgb_img = np.array(Image.open(rgb_path))

    # 加载热力图
    thermal_path = os.path.join(THERMAL_DIR, "mlx90640_000001.npy")
    thermal_data = np.load(thermal_path)

    # 旋转RGB 90°顺时针
    rgb_rotated = np.rot90(rgb_img, k=-1)  # 顺时针旋转90°

    # 投影RGB标定点到热力图空间
    projected = transform_rgb_to_thermal(rgb_pts, img_h, img_w, params)
    thermal_pts_np = np.array(thermal_pts)

    # 计算误差
    errors = projected - thermal_pts_np
    rmse = np.sqrt(np.mean(errors[:, 0] ** 2 + errors[:, 1] ** 2))
    max_err = np.max(np.sqrt(errors[:, 0] ** 2 + errors[:, 1] ** 2))

    # 打印每个点的误差
    print(f"\n单点误差 (像素):")
    for i, (proj, gt, err) in enumerate(zip(projected, thermal_pts_np, errors)):
        dist = np.sqrt(err[0] ** 2 + err[1] ** 2)
        print(f"  点{i+1}: 投影({proj[0]:.2f}, {proj[1]:.2f}) → 真值({gt[0]:.0f}, {gt[1]:.0f}) 误差={dist:.3f}")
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

    # 3. 热力图可视化 (插值到更大尺寸便于观察)
    ax = axes[0, 2]
    thermal_interp = Image.fromarray(thermal_data).resize((THERMAL_W * 8, THERMAL_H * 8), Image.BICUBIC)
    thermal_interp = np.array(thermal_interp) / 255.0 * 100  # 简单归一化显示
    ax.imshow(thermal_data, cmap='inferno', aspect='auto')
    # 绘制裁剪区域
    rect = Rectangle((crop_x - 0.5, crop_y - 0.5), crop_w, crop_h,
                     linewidth=2, edgecolor='cyan', facecolor='none', linestyle='--', label='裁剪区域')
    ax.add_patch(rect)
    # 目标点(红色)
    ax.scatter(thermal_pts_np[:, 0], thermal_pts_np[:, 1], c='red', s=100, marker='*', label='目标点', zorder=5)
    # 投影点(蓝色)
    ax.scatter(projected[:, 0], projected[:, 1], c='blue', s=80, marker='o', label='投影点', zorder=4)
    for i, pt in enumerate(projected):
        ax.annotate(f'{i+1}', (pt[0], pt[1]), fontsize=10, color='white',
                    ha='center', va='bottom', fontweight='bold')
    ax.set_title(f'热力图 ({THERMAL_H}×{THERMAL_W}) + 投影对比', fontsize=12)
    ax.set_xlabel(f'RMSE={rmse:.3f}, MaxErr={max_err:.3f}')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 4. 误差向量图 (在热力图空间)
    ax = axes[1, 0]
    ax.imshow(np.zeros((THERMAL_H, THERMAL_W)), cmap='gray', alpha=0.3, aspect='auto')
    for i, (proj, gt) in enumerate(zip(projected, thermal_pts_np)):
        ax.arrow(gt[0], gt[1], proj[0] - gt[0], proj[1] - gt[1],
                 head_width=0.3, head_length=0.3, fc='red', ec='red', alpha=0.7)
        ax.scatter(gt[0], gt[1], c='green', s=40, marker='x')
        ax.annotate(f'{i+1}', (gt[0], gt[1]), fontsize=9, color='green',
                    ha='center', va='bottom')
    ax.set_title('误差向量 (绿×=目标, 箭头=投影方向)', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-1, THERMAL_W)
    ax.set_ylim(THERMAL_H, -1)

    # 5. 参数详情
    ax = axes[1, 1]
    ax.axis('off')
    info_text = (
        "优化参数结果:\n"
        f"  crop_x  = {crop_x:.2f}\n"
        f"  crop_y  = {crop_y:.2f}\n"
        f"  crop_w  = {crop_w:.2f}\n"
        f"  crop_h  = {crop_h:.2f}\n"
        f"  scale_x = {sx:.4f}\n"
        f"  scale_y = {sy:.4f}\n\n"
        f"误差统计:\n"
        f"  RMSE     = {rmse:.4f} px\n"
        f"  MaxError = {max_err:.4f} px\n"
        f"  点数     = {len(rgb_pts)}"
    )
    ax.text(0.1, 0.9, info_text, transform=ax.transAxes, fontsize=12,
            verticalalignment='top', fontfamily='monospace',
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

    plt.suptitle('标定效果评估 — 顺时针旋转90° + 裁剪 + 缩放', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.show()

    return rmse, max_err


def main():
    print("=" * 70)
    print("  标定优化测试 — 顺时针旋转90° + 裁剪(Crop) + 缩放(Scale)")
    print("=" * 70)

    # 加载标定点
    rgb_pts, thermal_pts = load_calibration_points()
    print(f"\n标定点数: {len(rgb_pts)}")
    print(f"RGB点: {rgb_pts.tolist()}")
    print(f"热力图点: {thermal_pts.tolist()}")

    # 优化参数
    print("\n[1/3] 正在优化变换参数...")
    best_params = optimize_params(rgb_pts, thermal_pts, img_h=240, img_w=240)

    # 打印最优参数
    print("\n[2/3] 最优参数:")
    param_names = ['crop_x', 'crop_y', 'crop_w', 'crop_h', 'scale_x', 'scale_y']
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
        "method": "rotate90_crop_scale",
        "params": {
            "crop_x": float(best_params[0]),
            "crop_y": float(best_params[1]),
            "crop_w": float(best_params[2]),
            "crop_h": float(best_params[3]),
            "scale_x": float(best_params[4]),
            "scale_y": float(best_params[5]),
        },
        "rmse": float(rmse),
        "max_error": float(max_err),
    }
    with open("calibration_params.json", "w") as f:
        json.dump(output_params, f, indent=2)
    print(f"\n参数已保存到 calibration_params.json")


if __name__ == "__main__":
    main()