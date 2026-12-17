"""
================================================================
 测量第 4 步：底部扇轮逐帧转角
   1. 圆心/半径：在若干帧里取扇轮上沿（每列从下往上第一个白底像素），拟合圆
   2. 每帧把扇环展开成极坐标长条，和上一帧做相位相关，得到逐帧转角增量，累加
   uv run python measure/fan.py ref/reference.mp4 data/fan.json
================================================================
"""
import json
import subprocess
import sys

import cv2
import numpy as np

sys.path.insert(0, "measure")
from cards import FAN_TOP, load_video_lab  # noqa: E402

ANG_BINS = 2880        # 每 0.125° 一格


def fit_circle(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    A = np.stack([xs, ys, np.ones_like(xs)], 1)
    b = -(xs ** 2 + ys ** 2)
    (D, E, F), *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = -D / 2, -E / 2
    return cx, cy, float(np.sqrt(cx ** 2 + cy ** 2 - F))


def main():
    vid, out = sys.argv[1:3]
    lab = load_video_lab(vid)
    n, H, W = lab.shape[:3]
    bg = np.median(lab[:, :int(0.06 * H)].reshape(-1, 3), axis=0)
    xs_all, ys_all = [], []
    for i in range(0, n, 25):
        de = np.sqrt(((lab[i] - bg) ** 2).sum(-1))
        sat = np.sqrt(lab[i, ..., 1] ** 2 + lab[i, ..., 2] ** 2)
        col = (sat > 25) & (de > 15)            # 色条本体（卡头白纸不算）
        for x in range(0, W, 2):
            ys = np.nonzero(col[int(FAN_TOP * H):, x])[0]
            if len(ys):
                xs_all.append(x); ys_all.append(int(FAN_TOP * H) + ys.min())
    xs_all, ys_all = np.array(xs_all, float), np.array(ys_all, float)
    # 上沿是一圈圆弧：取每列最高点的中位，稳健拟合
    cx, cy, r = fit_circle(xs_all, ys_all)
    for _ in range(3):
        d = np.abs(np.hypot(xs_all - cx, ys_all - cy) - r)
        keep = d < np.percentile(d, 70)
        cx, cy, r = fit_circle(xs_all[keep], ys_all[keep])
    print(f"扇轮圆心 ({cx*4:.0f}, {cy*4:.0f}) 半径 {r*4:.0f}（原片像素）", file=sys.stderr)

    # 极坐标展开色条带（r*0.72 .. r*0.97）
    rad = int(r)
    strips = []
    for i in range(n):
        img = lab[i, ..., 0]
        pol = cv2.warpPolar(img, (rad, ANG_BINS), (cx, cy), rad, cv2.WARP_POLAR_LINEAR)
        band = pol[:, int(rad * 0.72): int(rad * 0.97)].astype(np.float32)
        strips.append(band - band.mean())
    # 只看画面里露出的那段角度（上半圈），避免越界的黑边主导
    ang = (np.arange(ANG_BINS) / ANG_BINS) * 360.0
    vis = (ang > 200) & (ang < 340)
    rot = [0.0]
    win = np.hanning(int(vis.sum()))[:, None].astype(np.float32)
    for i in range(1, n):
        a, b = strips[i - 1][vis] * win, strips[i][vis] * win
        (dx, dy), _ = cv2.phaseCorrelate(a.T.copy(), b.T.copy())
        rot.append(rot[-1] + dy * 0 + dx * 0 + (360.0 / ANG_BINS) * cv2.phaseCorrelate(a, b)[0][1])
    json.dump({"center": [cx * 4, cy * 4], "radius": r * 4, "rot_deg": [round(v, 3) for v in rot]},
              open(out, "w"))
    rr = np.array(rot)
    for i in range(0, n, 10):
        print(i, f"{rr[i]:8.2f}", f"Δ{rr[i]-rr[i-1] if i else 0:+.2f}")


if __name__ == "__main__":
    main()
