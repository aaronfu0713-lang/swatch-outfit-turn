"""
================================================================
 测量第 2 步：清理卡片轨迹
   1. 角度展开成连续值
   2. 剔除和前后几帧对不上的帧（局部二次拟合残差过大），空当线性插值补齐
   3. 两端：卡已停住 → 原地保持到时间窗尽头；卡还在动 → 按末端速度匀速外推到出画
      进场一侧外推不早于原始跟踪的第一帧前 3 帧
   uv run python measure/clean_tracks.py data/cards.json data/cards_clean.json
================================================================
"""
import json
import math
import sys

import numpy as np

HALF = 3              # 局部拟合半窗
HOLD_SPEED = 3.0      # 每帧位移小于这个（原片像素）算停住
MAX_EXTRA = 40


def unwrap_deg(a: np.ndarray) -> np.ndarray:
    return np.degrees(np.unwrap(np.radians(a), period=2 * math.pi))


def local_residual(f: np.ndarray, P: np.ndarray, i: int) -> float:
    m = (np.abs(f - f[i]) <= HALF) & (np.arange(len(f)) != i)
    if m.sum() < 4:
        return 0.0
    r = 0.0
    for ch, w in ((0, 1.0), (1, 1.0), (2, 6.0)):     # 1 度 ≈ 6 像素
        c = np.polyfit(f[m], P[m, ch], 2)
        r = max(r, w * abs(np.polyval(c, f[i]) - P[i, ch]))
    return r


_CARD_WH = [0.0, 0.0]


def offscreen(p, W, H, diag) -> bool:
    """卡在画面里的面积不到 2% 就算出画。"""
    import cv2
    w, h = _CARD_WH
    r = math.radians(p[2]); c, s = math.cos(r), math.sin(r)
    pts = np.array([(p[0] + u * c - v * s, p[1] + u * s + v * c)
                    for u, v in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))], np.float32)
    frame = np.array([(0, 0), (W, 0), (W, H), (0, H)], np.float32)
    inter, _ = cv2.intersectConvexConvex(pts, frame)
    return inter < 0.02 * w * h


def clean(card: dict, W: int, H: int, win: tuple[int, int]) -> dict:
    fs = np.array(sorted(map(int, card["track"])))
    P = np.array([card["track"][str(f)][:3] for f in fs], float)
    P[:, 2] = unwrap_deg(P[:, 2])
    size = min(card["w"], card["h"])
    diag = 0.5 * math.hypot(card["w"], card["h"])
    _CARD_WH[:] = [card["w"], card["h"]]

    good = (fs >= win[0]) & (fs <= win[1])
    # 从停住那帧往两边走，一旦中心出画（超过半条对角线）就截断：之后跟到的都是虚影
    h = int(np.argmin(np.abs(fs - card["hold_frame"])))
    for rng_ in (range(h, -1, -1), range(h, len(fs))):
        cut = False
        for i in rng_:
            if cut or offscreen(P[i], W, H, diag):
                cut = True
                good[i] = False
    for _ in range(len(fs)):
        idx = np.nonzero(good)[0]
        if len(idx) < 8:
            break
        res = np.array([local_residual(fs[idx], P[idx], j) for j in range(len(idx))])
        thr = max(0.06 * size, 5 * np.median(res) + 1e-6)
        if not (res > thr).any():
            break
        good[idx[np.argmax(res)]] = False if res.max() > thr else True
    # 末端连续坏帧之外的部分作为可信段
    gi = np.nonzero(good)[0]
    f_good, p_good = fs[gi], P[gi]
    full_f = np.arange(f_good[0], f_good[-1] + 1)
    full = np.stack([np.interp(full_f, f_good, p_good[:, k]) for k in range(3)], 1)
    out = {int(f): p for f, p in zip(full_f, full)}

    for side in (-1, 1):
        f = int(full_f[0] if side < 0 else full_f[-1])
        p = full[0] if side < 0 else full[-1]
        q = full[1] if side < 0 else full[-2]
        v = p - q                                   # 朝外的每帧变化
        limit = (max(win[0], fs[0] - 3) if side < 0 else win[1])
        moving = math.hypot(v[0], v[1]) > HOLD_SPEED
        for _ in range(MAX_EXTRA):
            f += side
            if (side < 0 and f < limit) or (side > 0 and f > limit):
                break
            if moving:
                p = p + v
            out[f] = p.copy()
            if moving and offscreen(p, W, H, diag):
                break
    c = dict(card)
    c["track"] = {str(f): list(map(float, out[f])) + [1.0] for f in sorted(out)}
    c["visible"] = [int(min(out)), int(max(out))]
    c["measured"] = [int(f_good[0]), int(f_good[-1])]
    c["dropped"] = [int(f) for f in fs[~good]]
    return c


def main():
    src, dst = sys.argv[1:3]
    d = json.load(open(src))
    holds = sorted({c["hold_frame"] for c in d["cards"]})
    cards = []
    for c in d["cards"]:
        k = holds.index(c["hold_frame"])
        win = (holds[k - 1] if k > 0 else 0, holds[k + 1] if k + 1 < len(holds) else d["frames"] - 1)
        cc = clean(c, d["width"], d["height"], win)
        print(f"L{c['look']+1}{c['slot']} 实测 {cc['measured']} 剔除 {len(cc['dropped'])} 帧 → 区间 {cc['visible']}")
        cards.append(cc)
    d["cards"] = cards
    json.dump(d, open(dst, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
