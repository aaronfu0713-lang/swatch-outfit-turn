"""
================================================================
 动作数据：从参考视频量出来的逐帧数据（data/motion.json）
 提供与「设计编排」相同的查询接口：某一时刻每张卡、扇轮、人物的状态。
 坐标是比例（x 按宽、y 按高；卡和扇轮的尺寸按宽），角度为图像坐标系顺时针。
================================================================
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CardState:
    look: int
    slot: int
    x: float          # 比例
    y: float
    deg_cw: float     # 顺时针角度
    w: float          # 色面宽 / 画面宽
    h: float
    header: str


@dataclass(frozen=True)
class FanState:
    x: float
    y: float
    radius: float     # / 画面宽
    rot_cw: float


@dataclass(frozen=True)
class PersonState:
    yaw: float        # 度，持续增大
    scale: float      # 相对停住时的大小
    head_top: float   # 头顶 y（比例）
    look: int         # 这一刻穿哪一套（-1 = 开场那套黑白）


class MeasuredMotion:
    def __init__(self, path: str | Path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.fps = float(d["source"]["fps"])
        self.n = int(d["source"]["frames"])
        self.aspect = d["source"]["height"] / d["source"]["width"]
        self.cards = []
        for c in d["cards"]:
            fr = np.array(sorted(int(f) for f in c["track"]))
            arr = np.array([c["track"][str(f)] for f in fr], float)
            self.cards.append((c, fr, arr))
        self.fan = np.array(d["fan"]["pose"], float)
        p = d["person"]
        self.yaw = np.array(p["yaw_deg"], float)
        self.pscale = np.array(p["scale"], float)
        self.head_top = np.array(p["head_top"], float)
        self.height = float(p["height"])
        self.swaps = list(p["swap_frames"])

    # ---- 比例坐标 → 输出像素：按宽等比缩放，上下居中（多出的裁掉、不够的留白） ----
    def px(self, x: float, y: float, W: int, H: int) -> tuple[float, float]:
        return x * W, y * self.aspect * W + (H - self.aspect * W) / 2

    # ---- 时间 → 参考帧（小数） ----
    def frame_at(self, t_s: float) -> float:
        return t_s * self.fps

    @property
    def duration_s(self) -> float:
        return (self.n - 1) / self.fps

    @staticmethod
    def _lerp(arr: np.ndarray, f: float) -> np.ndarray:
        f = min(max(f, 0.0), len(arr) - 1.0)
        i = int(math.floor(f)); j = min(i + 1, len(arr) - 1); t = f - i
        return arr[i] * (1 - t) + arr[j] * t

    def cards_at(self, f: float) -> list[CardState]:
        out = []
        for c, fr, arr in self.cards:
            if f < fr[0] or f > fr[-1]:
                continue
            k = np.searchsorted(fr, f)
            if k == 0:
                p = arr[0]
            else:
                f0, f1 = fr[k - 1], fr[k]
                t = (f - f0) / max(1, f1 - f0)
                p = arr[k - 1] * (1 - t) + arr[k] * t
            out.append(CardState(c["look"], c["slot"], p[0], p[1], p[2], c["w"], c["h"], c["header"]))
        # 绘制顺序：先旧套后新套；同套里按测量时的上下次序（下面的先画）
        out.sort(key=lambda s: (s.look, -s.slot))
        return out

    def fan_at(self, f: float) -> FanState:
        p = self._lerp(self.fan, f)
        return FanState(p[0], p[1], p[2], p[3])

    def person_at(self, f: float) -> PersonState:
        look = -1
        for i, s in enumerate(self.swaps):
            if f >= s:
                look = i
        return PersonState(float(self._lerp(self.yaw, f)), float(self._lerp(self.pscale, f)),
                           float(self._lerp(self.head_top, f)), look)
