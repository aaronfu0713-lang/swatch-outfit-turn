"""
================================================================
 场景：给定帧号，画出背景层、前景扇轮层、每套的上色遮罩
----------------------------------------------------------------
 合成顺序（由合成器负责）：背景 + 大色卡 → 人物 → 扇轮
 遮罩 masks[i]：画面上第 i 套的卡盖住的地方（最上面那张卡说了算），
 人物在这里显示第 i 套的彩色，其余地方是黑白。
================================================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import easing as ez
from .choreo import CARD_SIZE, poses_at
from .config import Show
from .raster import over, place
from .motion import MeasuredMotion
from .textures import FAN_COLOR_OUTER, card_texture, fan_texture

BG = np.array([0.972, 0.970, 0.965], np.float32)   # 棚拍白
FAN_STRIPS = 40
FAN_RADIUS = 0.34       # 扇轮半径 / 画面高
FAN_CENTER_Y = 1.13     # 扇轮圆心 / 画面高（在画面下方）
TICK_BEATS = 0.4        # 扇轮每拍跳一格用多久
LOOK_SPIN_STEPS = 4     # 换装那一下多转几格


@dataclass
class Layers:
    back: np.ndarray            # H×W×3，背景 + 大色卡（不透明）
    fan: np.ndarray             # H×W×4，扇轮（预乘）
    masks: list[np.ndarray]     # 每套一张 H×W，0..1


class Scene:
    """motion 为 None 时用我们自己设计的编排（choreo）；否则按测量数据。"""

    def __init__(self, show: Show, motion: MeasuredMotion | None = None):
        self.show = show
        self.motion = motion
        W = show.width
        if motion is None:
            size = int(CARD_SIZE * W)
            self.cards = [[card_texture(c, size, size, "top", show.font_path, show.seed + 10 * i + k)
                           for k, c in enumerate(lk.colors)] for i, lk in enumerate(show.looks)]
        else:
            self.cards = {}
            for c, _, _ in motion.cards:
                lk, sl = c["look"], c["slot"]
                col = show.looks[lk].colors[sl]
                self.cards[(lk, sl)] = card_texture(col, int(round(c["w"] * W)), int(round(c["h"] * W)),
                                                    c["header"], show.font_path, show.seed + 10 * lk + sl)
        self.fan_r = int(FAN_RADIUS * show.height)
        self.fan_tex = fan_texture(self.fan_r, FAN_STRIPS, show.font_path, show.seed)

    @property
    def n_frames(self) -> int:
        if self.motion is None:
            return self.show.n_frames
        return int(self.motion.duration_s * self.show.fps) + 1

    # -----------------------------------------------------------
    #  扇轮转角：每拍跳一格，换装时多转几格
    # -----------------------------------------------------------
    def fan_angle(self, beat: float) -> float:
        step = 360.0 / FAN_STRIPS
        fl = math.floor(beat)
        ticks = fl + ez.in_out_sine((beat - fl) / TICK_BEATS)
        spin = sum(ez.smoothstep((beat - (self.show.land_beat(i) - 0.7)) / 0.7)
                   for i in range(len(self.show.looks)))
        return -step * (ticks + LOOK_SPIN_STEPS * spin)

    # -----------------------------------------------------------
    #  测量模式：某个时刻（秒）的瞬时画面
    # -----------------------------------------------------------
    def _instant_measured(self, t_s: float) -> Layers:
        W, H = self.show.width, self.show.height
        n = len(self.show.looks)
        f = self.motion.frame_at(t_s)
        back = np.zeros((H, W, 4), np.float32)
        masks = [np.zeros((H, W), np.float32) for _ in range(n)]
        for c in self.motion.cards_at(f):
            if c.look >= n:
                continue
            r = place(self.cards[(c.look, c.slot)], *self.motion.px(c.x, c.y, W, H), -c.deg_cw, 1.0, W, H)
            if r is None:
                continue
            tex, (x0, y0, x1, y1) = r
            over(back, tex, (x0, y0, x1, y1))
            a = tex[..., 3]
            for j in range(n):
                m = masks[j][y0:y1, x0:x1]
                if j == c.look:
                    m += a * (1.0 - m)
                else:
                    m *= (1.0 - a)
        fan = np.zeros((H, W, 4), np.float32)
        fs = self.motion.fan_at(f)
        sc = fs.radius * W / (FAN_COLOR_OUTER * self.fan_r)
        r = place(self.fan_tex, *self.motion.px(fs.x, fs.y, W, H), -fs.rot_cw, sc, W, H)
        if r is not None:
            over(fan, *r)
        rgb = back[..., :3] + BG * (1.0 - back[..., 3:4])
        return Layers(rgb, fan, masks)

    # -----------------------------------------------------------
    #  设计编排模式：某个时刻（拍）的瞬时画面
    # -----------------------------------------------------------
    def _instant(self, beat: float) -> Layers:
        W, H = self.show.width, self.show.height
        n = len(self.show.looks)
        back = np.zeros((H, W, 4), np.float32)
        masks = [np.zeros((H, W), np.float32) for _ in range(n)]

        for p in poses_at(self.show, beat):
            r = place(self.cards[p.look][p.slot], p.cx, p.cy, p.angle, p.scale, W, H)
            if r is None:
                continue
            tex, (x0, y0, x1, y1) = r
            over(back, tex, (x0, y0, x1, y1))
            a = tex[..., 3]
            for j in range(n):
                m = masks[j][y0:y1, x0:x1]
                if j == p.look:
                    m += a * (1.0 - m)
                else:
                    m *= (1.0 - a)

        fan = np.zeros((H, W, 4), np.float32)
        cy = FAN_CENTER_Y * H
        r = place(self.fan_tex, W / 2.0, cy, self.fan_angle(beat), 1.0, W, H)
        if r is not None:
            over(fan, *r)

        rgb = back[..., :3] + BG * (1.0 - back[..., 3:4])
        return Layers(rgb, fan, masks)

    # -----------------------------------------------------------
    #  一帧：快门内多次采样取平均 = 运动模糊
    # -----------------------------------------------------------
    def frame(self, fi: int) -> Layers:
        s = self.show
        k = max(1, s.motion_blur_samples)
        t0 = fi / s.fps
        acc: Layers | None = None
        for j in range(k):
            dt = (j / k - 0.5 + 0.5 / k) * s.shutter / s.fps if k > 1 else 0.0
            L = (self._instant(s.beat_at(t0 + dt)) if self.motion is None
                 else self._instant_measured(max(0.0, t0 + dt)))
            if acc is None:
                acc = L
            else:
                acc.back += L.back
                acc.fan += L.fan
                for a, b in zip(acc.masks, L.masks):
                    a += b
        assert acc is not None
        if k > 1:
            acc.back /= k
            acc.fan /= k
            for m in acc.masks:
                m /= k
        return acc
