"""
================================================================
 合成：背景与大色卡 → 人 → 扇轮
----------------------------------------------------------------
   人按测量的角度从转身素材里取帧；穿哪一套由换装帧决定（开场用第 1 套）
   人身上只有被「这一套的色卡」盖住的地方显示原色，其余是黑白
   快速转身时在快门时间里多取几个角度平均，得到运动模糊
================================================================
"""
from __future__ import annotations

import math
from collections.abc import Iterator

import cv2
import numpy as np

from .motion import MeasuredMotion
from .person import Turntable
from .scene import Scene

LUMA = np.array([0.299, 0.587, 0.114], np.float32)
MAX_PERSON_SAMPLES = 10


class Compositor:
    def __init__(self, scene: Scene, motion: MeasuredMotion, clips: list[Turntable]):
        self.scene, self.motion, self.clips = scene, motion, clips
        self.show = scene.show

    # -----------------------------------------------------------
    #  人：某一时刻（参考帧号，小数）的预乘 RGBA，已摆到输出画面
    # -----------------------------------------------------------
    def _person(self, fi: int) -> tuple[np.ndarray, int]:
        s, mo = self.show, self.motion
        t0 = fi / s.fps
        ps = mo.person_at(mo.frame_at(t0))
        tt = self.clips[max(ps.look, 0)]
        # 快门内的角度跨度 → 取样数
        half = 0.5 * s.shutter / s.fps
        y0 = mo.person_at(mo.frame_at(max(0.0, t0 - half))).yaw
        y1 = mo.person_at(mo.frame_at(t0 + half)).yaw
        n = min(MAX_PERSON_SAMPLES, max(1, math.ceil(abs(y1 - y0) / abs(tt.meta.deg_per_frame))))
        if n == 1:
            rgba = tt.sample(ps.yaw)
            prem = np.dstack([rgba[..., :3] * rgba[..., 3:4], rgba[..., 3]])
        else:
            prem = None
            for j in range(n):
                yaw = y0 + (y1 - y0) * (j + 0.5) / n
                r = tt.sample_nearest(yaw)
                p = np.dstack([r[..., :3] * r[..., 3:4], r[..., 3]])
                prem = p if prem is None else prem + p
            prem /= n
        # 摆位：素材里的「中线、头顶」→ 输出画面中线、测量的头顶
        W, H = s.width, s.height
        k = mo.height * mo.aspect * W * ps.scale / tt.height
        cx, top = tt.anchor
        X, Y = mo.px(0.5, ps.head_top, W, H)
        M = np.float32([[k, 0, X - k * cx], [0, k, Y - k * top]])
        out = cv2.warpAffine(prem, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        return out, ps.look

    def _fan_behind(self, fi: int) -> bool:
        """扇轮顶边在人脚之上（开场扇面在人身后）时，扇轮画在人后面。"""
        mo = self.motion
        f = mo.frame_at(fi / self.show.fps)
        fs, ps = mo.fan_at(f), mo.person_at(f)
        fan_top = fs.y - fs.radius / mo.aspect
        feet = ps.head_top + mo.height * ps.scale
        return fan_top < feet

    # -----------------------------------------------------------
    #  一帧成片（0..1 浮点 RGB）
    # -----------------------------------------------------------
    def frame(self, fi: int) -> np.ndarray:
        L = self.scene.frame(fi)
        person, look = self._person(fi)
        a = person[..., 3:4]
        col = np.where(a > 1e-4, person[..., :3] / np.maximum(a, 1e-4), 0)
        gray = (col @ LUMA)[..., None]
        m = L.masks[look][..., None] if look >= 0 else 0.0
        col = gray + (col - gray) * m
        fan_a, fan_p = L.fan[..., 3:4], L.fan[..., :3]
        if self._fan_behind(fi):
            img = L.back * (1 - fan_a) + fan_p
            img = img * (1 - a) + col * a
        else:
            img = L.back * (1 - a) + col * a
            img = img * (1 - fan_a) + fan_p
        return np.clip(img, 0, 1)

    def frames(self) -> Iterator[np.ndarray]:
        for fi in range(self.scene.n_frames):
            yield self.frame(fi)
