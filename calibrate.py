import json
import os
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ---------- Configuration ----------
RGB_DIR    = r"D:\Projects\FireAlarm\calibration\rgb"
THERMAL_DIR = r"D:\Projects\FireAlarm\calibration\thermal"
OUTPUT_JSON = r"D:\Projects\FireAlarm\calibration_points.json"
NUM_PAIRS   = 7   # 001 .. 007
# -----------------------------------

# Store collected points
rgb_pts     = []
thermal_pts = []

def onclick_rgb(event):
    """Callback for clicks on the RGB image."""
    if event.xdata is None or event.ydata is None:
        return
    ix, iy = int(round(event.xdata)), int(round(event.ydata))
    rgb_pts.append([ix, iy])
    print(f"  [RGB]   Point {len(rgb_pts)}: ({ix}, {iy})")
    # Disconnect after first click
    plt.disconnect(bind_id_rgb)
    plt.close(event.canvas.figure)

def onclick_thermal(event):
    """Callback for clicks on the thermal image."""
    if event.xdata is None or event.ydata is None:
        return
    ix, iy = int(round(event.xdata)), int(round(event.ydata))
    thermal_pts.append([ix, iy])
    print(f"  [Thermal] Point {len(thermal_pts)}: ({ix}, {iy})")
    plt.disconnect(bind_id_thermal)
    plt.close(event.canvas.figure)

def main():
    global bind_id_rgb, bind_id_thermal

    print("=" * 60)
    print("交互式手动标注校准点")
    print(f"共 {NUM_PAIRS} 组图片，每组需在 RGB 和 Thermal 图上各点一个对应特征点。")
    print("操作说明：")
    print("  - 点击图片即可标记该点")
    print("  - 点击一次后自动关闭窗口并进入下一张")
    print("  - 若点错可关闭窗口重来（当前组会重置）")
    print("=" * 60)

    for i in range(1, NUM_PAIRS + 1):
        rgb_path     = os.path.join(RGB_DIR,    f"ov2640_{i:06d}.bmp")
        thermal_path = os.path.join(THERMAL_DIR, f"mlx90640_{i:06d}.png")

        if not os.path.exists(rgb_path):
            print(f"[跳过] {rgb_path} 不存在")
            continue
        if not os.path.exists(thermal_path):
            print(f"[跳过] {thermal_path} 不存在")
            continue

        print(f"\n--- 第 {i}/{NUM_PAIRS} 组 ---")

        # -------- RGB --------
        print(f"  请点击 RGB 图上的特征点 …")
        rgb_img = np.array(Image.open(rgb_path))
        fig_rgb, ax_rgb = plt.subplots(figsize=(6, 5))
        ax_rgb.imshow(rgb_img)
        ax_rgb.set_title(f"RGB #{i} – 点击特征点")
        ax_rgb.axis("on")
        bind_id_rgb = fig_rgb.canvas.mpl_connect("button_press_event", onclick_rgb)
        plt.tight_layout()
        plt.show()

        # -------- Thermal --------
        print(f"  请点击 Thermal 图上的对应特征点 …")
        thermal_img = np.array(Image.open(thermal_path))
        fig_th, ax_th = plt.subplots(figsize=(6, 5))
        ax_th.imshow(thermal_img, cmap="inferno")
        ax_th.set_title(f"Thermal #{i} – 点击对应点")
        ax_th.axis("on")
        bind_id_thermal = fig_th.canvas.mpl_connect("button_press_event", onclick_thermal)
        plt.tight_layout()
        plt.show()

    # --- Save ---
    data = {
        "rgb_pts":     rgb_pts,
        "thermal_pts": thermal_pts
    }
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\n✓ 已保存 {len(rgb_pts)} 个点对到 {OUTPUT_JSON}")
    print("RGB 点：", rgb_pts)
    print("Thermal 点：", thermal_pts)

if __name__ == "__main__":
    main()