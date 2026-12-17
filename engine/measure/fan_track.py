"""
================================================================
 测量第 4 步：底部扇轮逐帧位姿（圆心、半径、转角）
----------------------------------------------------------------
   1. 圆：每一帧取扇轮色条上沿（挡掉人和已量好的大色卡），稳健拟合圆，
      再沿时间做中值平滑。逐帧直接拟合，不会累积漂移。
   2. 转角：用这一帧的圆把色条环带展开成「角度 × 半径比例」的长条，
      和上一帧在角度方向做相位相关，得到增量，累加。
   uv run python measure/fan_track.py ref/reference.mp4 data/ref_person data/cards_clean.json data/fan.json
================================================================
"""
import argparse
import json
import math
import subprocess
import sys

import cv2
import numpy as np
from scipy.linalg import fractional_matrix_power
from scipy.ndimage import median_filter

sys.path.insert(0, "measure")
from cards import load_person  # noqa: E402
from fan import fit_circle  # noqa: E402

S = 0.5            # 在 1/2 尺寸上量
ANG_RES = 0.1      # 展开时每格 0.1°
BAND = (0.70, 0.96)
ANCHOR = 150       # 开场动作结束、扇轮落定的帧


def read_rgb(path: str, W: int, H: int) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={W}:{H}:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def card_mask(cards: list, fi: int, W: int, H: int, scale: float) -> np.ndarray:
    m = np.zeros((H, W), np.uint8)
    for c in cards:
        p = c["track"].get(str(fi))
        if p is None:
            continue
        cx, cy, deg, _ = p
        r = math.radians(deg); co, si = math.cos(r), math.sin(r)
        w, h = c["w"] * 1.25, c["h"] * 1.45            # 连卡头和运动模糊一起挡
        pts = [(cx + u * co - v * si, cy + u * si + v * co)
               for u, v in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))]
        cv2.fillConvexPoly(m, (np.array(pts) * scale).astype(np.int32), 1)
    return m


def circle_of(rgb: np.ndarray, block: np.ndarray, prev: tuple | None) -> tuple[float, float, float] | None:
    H, W = block.shape
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    col = (hsv[..., 1] > 70) & (hsv[..., 2] > 60) & (block == 0)
    xs, ys = [], []
    for x in range(0, W, 2):
        c = np.nonzero(col[:, x])[0]
        if len(c):
            # 每列最上面那段连续色块的上沿；若上方有遮挡（卡/人）紧邻，跳过这一列
            y = c.max()
            run = c[c > y - 400]
            y = run.min() if len(run) else y
            # 要求从这里往下一段都是彩色（扇轮是实心的）
            if col[y: y + 25, x].mean() > 0.8 and block[max(0, y - 6): y, x].sum() == 0:
                xs.append(x); ys.append(y)
    if len(xs) < 40:
        return None
    xs, ys = np.array(xs, float), np.array(ys, float)
    cx, cy, r = fit_circle(xs, ys)
    for _ in range(5):
        d = np.abs(np.hypot(xs - cx, ys - cy) - r)
        k = d < max(3.0, np.percentile(d, 55))
        if k.sum() < 20:
            break
        cx, cy, r = fit_circle(xs[k], ys[k])
    return cx, cy, r


def unwrap_band(gray: np.ndarray, c: tuple[float, float, float], n_ang: int) -> np.ndarray:
    cx, cy, r = c
    a = np.radians(np.arange(n_ang) * ANG_RES)[:, None]
    rr = (BAND[0] + (BAND[1] - BAND[0]) * np.linspace(0, 1, 48))[None, :] * r
    mx = (cx + rr * np.cos(a)).astype(np.float32)
    my = (cy + rr * np.sin(a)).astype(np.float32)
    return cv2.remap(gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("person_dir"); ap.add_argument("cards"); ap.add_argument("out")
    a = ap.parse_args()
    cards = json.load(open(a.cards))
    W0, H0 = cards["width"], cards["height"]
    W, H = int(W0 * S), int(H0 * S)
    rgb = read_rgb(a.video, W, H)
    n = len(rgb)
    person = load_person(a.person_dir, n, (H, W))

    circles = []
    for i in range(n):
        block = ((person[i] > 0.2) | (card_mask(cards["cards"], i, W, H, S) > 0)).astype(np.uint8)
        block = cv2.dilate(block, np.ones((9, 9), np.uint8))
        circles.append(circle_of(rgb[i], block, circles[-1] if circles else None))
    C = np.array([c if c is not None else (np.nan,) * 3 for c in circles], float)
    for k in range(3):                     # 缺的插值，再中值平滑
        v = C[:, k]; ok = ~np.isnan(v)
        C[:, k] = np.interp(np.arange(n), np.nonzero(ok)[0], v[ok])
        C[:, k] = median_filter(C[:, k], size=7, mode="nearest")

    # 转角 + 开场缩放：相邻帧特征点相似变换串接（转角与缩放对漂移不敏感）
    orb = cv2.ORB_create(4000, scaleFactor=1.2, nlevels=6, edgeThreshold=15)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    feats = []
    for i in range(n):
        valid = ((person[i] < 0.2) & (card_mask(cards["cards"], i, W, H, S) == 0)).astype(np.uint8) * 255
        valid[: int(0.25 * H)] = 0
        valid = cv2.erode(valid, np.ones((7, 7), np.uint8))
        feats.append(orb.detectAndCompute(cv2.cvtColor(rgb[i], cv2.COLOR_RGB2GRAY), valid))
    step = [np.eye(3)]                      # x_i = step_i · x_{i-1}
    for i in range(1, n):
        (k0, d0), (k1, d1) = feats[i - 1], feats[i]
        M = None
        if d0 is not None and d1 is not None and len(k0) > 10 and len(k1) > 10:
            ms = bf.match(d0, d1)
            if len(ms) >= 12:
                p0 = np.float32([k0[m.queryIdx].pt for m in ms]); p1 = np.float32([k1[m.trainIdx].pt for m in ms])
                M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=2.0)
                if M is not None and inl.sum() < 10:
                    M = None
        step.append(np.vstack([M, [0, 0, 1]]) if M is not None else None)

    # 逐帧匹配失败的一段：拿段前、段后两帧直接匹配，总变换均匀分给中间每一步
    def direct(i0, i1):
        (k0, d0), (k1, d1) = feats[i0], feats[i1]
        if d0 is None or d1 is None:
            return None
        ms = bf.match(d0, d1)
        if len(ms) < 12:
            return None
        p0 = np.float32([k0[m.queryIdx].pt for m in ms]); p1 = np.float32([k1[m.trainIdx].pt for m in ms])
        M, inl = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        return None if M is None or inl.sum() < 12 else np.vstack([M, [0, 0, 1]])
    i = 1
    while i < n:
        if step[i] is not None:
            i += 1; continue
        j = i
        while j < n and step[j] is None:
            j += 1
        a0, b0 = i - 1, min(j, n - 1)          # 段前一帧、段后一帧
        D = None
        for pad in range(0, 6):                # 实在配不上就往两边各多让几帧
            lo, hi = max(0, a0 - pad), min(n - 1, b0 + pad)
            D = direct(lo, hi)
            if D is not None:
                break
        k = hi - lo if D is not None else 1
        frac = np.real(fractional_matrix_power(D, 1.0 / k)) if D is not None else np.eye(3)
        for t in range(lo + 1, hi + 1):
            step[t] = frac
        print(f"补 {i}–{j - 1}（直接匹配 {lo}→{hi}{'' if D is not None else ' 失败，按不动处理'}）", file=sys.stderr)
        i = hi + 1

    # 转角：全程串接
    rot = np.zeros(n)
    for i in range(1, n):
        rot[i] = rot[i - 1] + math.degrees(math.atan2(step[i][1, 0], step[i][0, 0]))
    # 圆：锚点帧之后是一个不动的圆（逐帧拟合的中位数）；之前用串接变换从锚点推回去
    anchor = ANCHOR
    tail = slice(anchor, n)
    cx0, cy0, r0 = (float(np.median(C[tail, k])) for k in range(3))
    T = np.eye(3)
    for i in range(n):
        C[i] = (cx0, cy0, r0)
    for i in range(anchor - 1, -1, -1):
        T = T @ step[i + 1]                    # 锚点帧 → 第 i 帧 的逆变换累积：x_anchor = T · x_i
        Ti = np.linalg.inv(T)
        c = Ti @ np.array([cx0, cy0, 1.0])
        C[i] = (c[0], c[1], r0 * math.hypot(Ti[0, 0], Ti[1, 0]))
    out = [[C[i, 0] / S, C[i, 1] / S, C[i, 2] / S, rot[i]] for i in range(n)]
    json.dump({"fields": ["cx", "cy", "radius", "rot_deg"], "pose": [[round(v, 3) for v in p] for p in out]},
              open(a.out, "w"))
    for i in range(0, n, 10):
        print(i, " ".join(f"{v:8.1f}" for v in out[i]))


if __name__ == "__main__":
    main()
