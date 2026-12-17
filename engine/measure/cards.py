"""
================================================================
 测量第 1 步：大色卡逐帧位姿（中心、角度、边长、卡头朝向）
----------------------------------------------------------------
 思路：
   1. 在每套「卡停住」的那一帧，按颜色把三张卡找出来（扣掉人和底部扇轮），
      得到颜色、边长、初始位姿，并看卡头（有黑字的白条）在色面哪一边。
   2. 从这一帧往前、往后逐帧跟踪：在预测位置附近找一个旋转正方形，
      使它和「像这张卡颜色的像素」最吻合；人、其它卡、扇轮区域不计分。
   3. 卡看不见了（出画或全被挡）就停止，记录可见区间。
 用法：
   uv run python measure/cards.py ref/reference.mp4 data/ref_person data/cards.json \
          --holds 185,320,450,600
================================================================
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

SCALE = 0.25            # 在 1/4 尺寸上量
FAN_TOP = 0.84          # 画面高这个比例以下是扇轮，不计分
SIGMA_DE = 9.0          # 颜色相似度的宽度（ΔE）
EDGE_SOFT = 1.2         # 矩形边缘软化（像素）
CARD_LONG, CARD_SHORT = 234.0, 208.0   # 色面边长（1/4 尺寸像素），四套没被挡的卡量出来一致


# ---------------------------------------------------------------
#  读帧（整段读进内存，1/4 尺寸 Lab）
# ---------------------------------------------------------------
def load_video_lab(path: str) -> np.ndarray:
    w, h = map(int, subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                             "stream=width,height", "-of", "csv=p=0", path]).decode().split(",")[:2])
    sw, sh = int(w * SCALE), int(h * SCALE)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={sw}:{sh}:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    rgb = np.frombuffer(raw, np.uint8).reshape(-1, sh, sw, 3)
    lab = np.stack([cv2.cvtColor(f.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB) for f in rgb])
    return lab


def load_person(d: str, n: int, shape: tuple[int, int]) -> np.ndarray:
    out = np.zeros((n, *shape), np.float32)
    for i in range(n):
        p = Path(d) / f"{i:04d}.png"
        if p.exists():
            a = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
            out[i] = cv2.resize(a, shape[::-1])
    # 稍微膨胀，发丝边也算人
    k = np.ones((5, 5), np.uint8)
    return np.stack([cv2.dilate(m, k) for m in out])


# ---------------------------------------------------------------
#  数据结构
# ---------------------------------------------------------------
@dataclass
class CardRef:
    look: int
    slot: int
    lab: tuple[float, float, float]
    rgb_hex: str
    w: float
    h: float
    header: str                 # 卡头在色面哪一边：top/bottom/left/right（卡自身坐标）
    hold_frame: int
    track: dict[int, tuple[float, float, float, float]] = field(default_factory=dict)  # 帧 -> cx,cy,deg,s（原片像素）


# ---------------------------------------------------------------
#  软矩形与匹配分数
# ---------------------------------------------------------------
def soft_rect(xs: np.ndarray, ys: np.ndarray, cx: float, cy: float, deg: float, w: float, h: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    dx, dy = xs - cx, ys - cy
    u = dx * c + dy * s          # 卡自身坐标（图像坐标系 y 向下，deg 为顺时针）
    v = -dx * s + dy * c
    fu = 1.0 / (1.0 + np.exp(-(w / 2 - np.abs(u)) / EDGE_SOFT))
    fv = 1.0 / (1.0 + np.exp(-(h / 2 - np.abs(v)) / EDGE_SOFT))
    return fu * fv


def likelihood(lab: np.ndarray, ref: tuple[float, float, float]) -> np.ndarray:
    d2 = ((lab - np.array(ref, np.float32)) ** 2).sum(-1)
    return np.exp(-d2 / (2 * SIGMA_DE ** 2))


def fit_pose(P: np.ndarray, V: np.ndarray, init: tuple[float, float, float, float],
             w: float, h: float) -> tuple[tuple[float, float, float, float], float, float]:
    """在 init 附近找最吻合的 (cx, cy, deg, s)。返回位姿、残差、可见率。"""
    H, W = P.shape
    cx0, cy0, _, s0 = init
    R = 0.75 * max(w, h) * s0 + 40
    x0, x1 = int(max(0, cx0 - R)), int(min(W, cx0 + R))
    y0, y1 = int(max(0, cy0 - R)), int(min(H, cy0 + R))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return init, 1e9, 0.0
    ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    p, v = P[y0:y1, x0:x1], V[y0:y1, x0:x1]

    # 卡不缩放：只量 中心 + 角度
    def cost(q):
        m = soft_rect(xs, ys, q[0], q[1], q[2], w, h)
        return float((v * (p - m) ** 2).sum())

    res = minimize(cost, np.array(init[:3]), method="Nelder-Mead",
                   options={"xatol": 0.05, "fatol": 0.5, "maxiter": 300,
                            "initial_simplex": _simplex(init[:3])})
    q = (float(res.x[0]), float(res.x[1]), float(res.x[2]), 1.0)
    m = soft_rect(xs, ys, q[0], q[1], q[2], w, h)
    seen = float((m * v * p).sum() / max(1.0, m.sum()))
    return q, float(res.fun), seen  # type: ignore[return-value]


def _simplex(q):
    q = np.array(q, float)
    steps = np.array([6.0, 6.0, 4.0])
    return np.vstack([q] + [q + np.eye(3)[i] * steps[i] for i in range(3)])


# ---------------------------------------------------------------
#  停住的那一帧：认出三张卡
# ---------------------------------------------------------------
def detect_hold(lab: np.ndarray, person: np.ndarray, look: int, fi: int, bg_lab: np.ndarray) -> list[CardRef]:
    H, W = lab.shape[:2]
    de_bg = np.sqrt(((lab - bg_lab) ** 2).sum(-1))
    cand = (de_bg > 7) & (person < 0.3)
    cand[int(FAN_TOP * H):] = False
    pts = lab[cand].reshape(-1, 3)
    # 三类颜色（k-means），再各取最大连通域
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.2)
    _, lbl, cen = cv2.kmeans(pts.astype(np.float32), 3, None, crit, 8, cv2.KMEANS_PP_CENTERS)
    lab_map = np.full((H, W), -1, np.int32)
    lab_map[cand] = lbl.ravel()
    cards = []
    for k in range(3):
        m = (lab_map == k).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, cc, st, _ = cv2.connectedComponentsWithStats(m)
        if n < 2:
            continue
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        ys, xs = np.nonzero(cc == big)
        (cx, cy), (w, h), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
        c = tuple(float(t) for t in cen[k])
        rgb = cv2.cvtColor(np.array([[c]], np.float32), cv2.COLOR_LAB2RGB)[0, 0]
        hx = "#{:02X}{:02X}{:02X}".format(*[int(round(np.clip(t, 0, 1) * 255)) for t in rgb])
        # minAreaRect 的角度约定和 soft_rect 不一定同号：两个都试，取吻合的
        P = likelihood(lab, c)
        V = (person < 0.3).astype(np.float32); V[int(FAN_TOP * H):] = 0
        # 卡都一样大，只是长边朝向不同；四种组合都试，取吻合的
        trials = []
        for (cw, ch) in ((CARD_LONG, CARD_SHORT), (CARD_SHORT, CARD_LONG)):
            for sgn in (1.0, -1.0):
                q, err, _ = fit_pose(P, V, (float(cx), float(cy), sgn * float(ang), 1.0), cw, ch)
                trials.append((err, q, cw, ch))
        err, q, cw, ch = min(trials, key=lambda t: t[0])
        cards.append(CardRef(look, -1, c, hx, cw, ch, "", fi, {fi: q}))
    # 按高低排：上 0 中 1 下 2
    cards.sort(key=lambda c: c.track[fi][1])
    for i, c in enumerate(cards):
        c.slot = i
    return cards


def refine_and_header(lab_rgb_gray: np.ndarray, c: CardRef, fi: int) -> None:
    """卡头：色面四条边外侧一条带子里，黑字最多的那边。"""
    H, W = lab_rgb_gray.shape
    cx, cy, deg, s = c.track[fi]
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    r = math.radians(deg)
    u = (xs - cx) * math.cos(r) + (ys - cy) * math.sin(r)
    v = -(xs - cx) * math.sin(r) + (ys - cy) * math.cos(r)
    band = 0.20 * max(c.w, c.h)
    dark = lab_rgb_gray < 40
    sides = {
        "right": (u > c.w / 2) & (u < c.w / 2 + band) & (np.abs(v) < c.h / 2),
        "left": (u < -c.w / 2) & (u > -c.w / 2 - band) & (np.abs(v) < c.h / 2),
        "bottom": (v > c.h / 2) & (v < c.h / 2 + band) & (np.abs(u) < c.w / 2),
        "top": (v < -c.h / 2) & (v > -c.h / 2 - band) & (np.abs(u) < c.w / 2),
    }
    c.header = max(sides, key=lambda k: int((dark & sides[k]).sum()))


# ---------------------------------------------------------------
#  逐帧跟踪
# ---------------------------------------------------------------
def track_card(lab: np.ndarray, person: np.ndarray, c: CardRef, others: list[CardRef], step: int,
               lo: int, hi: int) -> None:
    n, H, W = lab.shape[:3]
    fan = np.ones((H, W), np.float32); fan[int(FAN_TOP * H):] = 0.0
    hist = [c.track[c.hold_frame]]
    fi = c.hold_frame + step
    misses = 0
    while lo <= fi < hi:
        prev = hist[-1]
        pred = prev if len(hist) < 2 else tuple(2 * a - b for a, b in zip(hist[-1], hist[-2]))
        P = likelihood(lab[fi], c.lab)
        occ = np.zeros((H, W), np.float32)
        for o in others:
            occ = np.maximum(occ, likelihood(lab[fi], o.lab))
        V = (1.0 - person[fi]) * fan * (1.0 - occ)
        q, err, seen = fit_pose(P, V, pred, c.w, c.h)
        if seen < 0.12:
            misses += 1
            if misses >= 2:
                break
            fi += step
            continue
        misses = 0
        c.track[fi] = q
        hist.append(q)
        fi += step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("person_dir"); ap.add_argument("out")
    ap.add_argument("--holds", required=True)
    a = ap.parse_args()
    lab = load_video_lab(a.video)
    n, H, W = lab.shape[:3]
    person = load_person(a.person_dir, n, (H, W))
    bg = np.median(lab[:, :int(0.06 * H)].reshape(-1, 3), axis=0)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", a.video, "-vf", f"scale={W}:{H}:flags=area,format=gray",
                          "-f", "rawvideo", "-"], capture_output=True, check=True).stdout
    gray = np.frombuffer(raw, np.uint8).reshape(-1, H, W)

    all_cards: list[CardRef] = []
    holds = list(map(int, a.holds.split(",")))
    for look, fi in enumerate(holds):
        lo = holds[look - 1] if look > 0 else 0
        hi = holds[look + 1] if look + 1 < len(holds) else n
        cards = detect_hold(lab[fi], person[fi], look, fi, bg)
        for c in cards:
            refine_and_header(gray[fi], c, fi)
        for c in cards:
            others = [o for o in cards if o is not c]
            track_card(lab, person, c, others, -1, lo, hi)
            track_card(lab, person, c, others, +1, lo, hi)
            fr = sorted(c.track)
            print(f"L{look+1} slot{c.slot} {c.rgb_hex} {c.w:.0f}x{c.h:.0f} 卡头={c.header} "
                  f"可见 {fr[0]}–{fr[-1]}", file=sys.stderr, flush=True)
        all_cards += cards

    inv = 1.0 / SCALE
    out = {"scale_measured": SCALE, "width": int(W * inv), "height": int(H * inv), "frames": int(n),
           "cards": [{**{k: v for k, v in asdict(c).items() if k != "track"},
                      "w": c.w * inv, "h": c.h * inv,
                      "track": {str(f): [p[0] * inv, p[1] * inv, p[2], p[3]] for f, p in sorted(c.track.items())}}
                     for c in all_cards]}
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
