"""
================================================================
 栅格：把预乘 RGBA 贴图按 中心/角度/缩放 贴进画布（只算包围盒）
================================================================
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def _bbox(w: int, h: int, cx: float, cy: float, deg: float, s: float,
          W: int, H: int) -> tuple[int, int, int, int] | None:
    r = math.radians(deg)
    c, si = abs(math.cos(r)), abs(math.sin(r))
    hw = 0.5 * s * (w * c + h * si) + 2
    hh = 0.5 * s * (w * si + h * c) + 2
    x0, y0 = max(0, int(cx - hw)), max(0, int(cy - hh))
    x1, y1 = min(W, int(math.ceil(cx + hw))), min(H, int(math.ceil(cy + hh)))
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def place(tex: np.ndarray, cx: float, cy: float, deg: float, s: float,
          W: int, H: int) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """把贴图中心放到 (cx, cy)，逆时针转 deg 度、缩放 s。
    返回 (包围盒内的预乘 RGBA, 包围盒)；完全出画返回 None。"""
    h, w = tex.shape[:2]
    box = _bbox(w, h, cx, cy, deg, s, W, H)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, s)
    M[0, 2] += cx - w / 2.0 - x0
    M[1, 2] += cy - h / 2.0 - y0
    out = cv2.warpAffine(tex, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, box


def over(dst: np.ndarray, src: np.ndarray, box: tuple[int, int, int, int]) -> None:
    """预乘 over：src 压在 dst 上（原地）。"""
    x0, y0, x1, y1 = box
    d = dst[y0:y1, x0:x1]
    d *= (1.0 - src[..., 3:4])
    d += src
