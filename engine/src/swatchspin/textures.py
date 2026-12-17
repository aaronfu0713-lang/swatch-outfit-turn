"""
================================================================
 贴图：大色卡、扇轮色条（预先画好，渲染时只做旋转平移）
 贴图统一为 float32 预乘 RGBA，0..1。
================================================================
"""
from __future__ import annotations

import colorsys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PAPER = (0.985, 0.982, 0.975)   # 卡头白纸色
FONT_CANDIDATES = (
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)


# ---------------------------------------------------------------
#  工具
# ---------------------------------------------------------------
def hex_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ([path] if path else []) + list(FONT_CANDIDATES):
        if p and Path(p).exists():
            try:
                return ImageFont.truetype(p, size, index=1 if p.endswith(".ttc") else 0)
            except OSError:
                return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _grain(h: int, w: int, rng: np.random.Generator, amount: float) -> np.ndarray:
    """纸面/布面的细颗粒，避免纯色块像电脑画的。"""
    n = rng.normal(0.0, 1.0, (h // 2 + 1, w // 2 + 1)).astype(np.float32)
    n = np.asarray(Image.fromarray(n).resize((w, h), Image.BILINEAR))
    return 1.0 + amount * n[..., None]


def _premul(rgb: np.ndarray, a: np.ndarray) -> np.ndarray:
    return np.concatenate([rgb * a[..., None], a[..., None]], axis=-1).astype(np.float32)


# ---------------------------------------------------------------
#  大色卡：色面（w×h）+ 一侧白色卡头（COLOR / #HEX）
#  贴图中心 = 色面中心；卡头伸在色面外面那一侧
# ---------------------------------------------------------------
HEADER_RATIO = 0.21     # 卡头厚度 / 色面短边


def card_texture(hex_color: str, w: int, h: int, header: str, font_path: str, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    head = int(min(w, h) * HEADER_RATIO)
    # 先按「卡头在上」画：色面宽 bw、高 bh
    bw, bh = (w, h) if header in ("top", "bottom") else (h, w)
    rgb = np.empty((bh + head, bw, 3), np.float32)
    rgb[:head] = PAPER
    rgb[head:] = hex_rgb(hex_color)
    rgb[head:] *= _grain(bh, bw, rng, 0.018)
    rgb[:head] *= _grain(head, bw, rng, 0.006)
    txt = Image.new("L", (bw, head), 0)
    d = ImageDraw.Draw(txt)
    d.text((int(bw * 0.05), int(head * 0.18)), "COLOR", font=_font(font_path, int(head * 0.27)), fill=255)
    d.text((int(bw * 0.05), int(head * 0.54)), hex_color.upper(), font=_font(font_path, int(head * 0.24)), fill=255)
    ink = np.asarray(txt, np.float32)[..., None] / 255.0
    rgb[:head] = rgb[:head] * (1 - ink) + 0.10 * ink
    rgb[head:head + 2] *= 0.88
    tex = _premul(np.clip(rgb, 0, 1), np.ones(rgb.shape[:2], np.float32))
    # 补一段透明，让色面居中（卡头那一侧之外对称）
    pad = np.zeros((head, bw, 4), np.float32)
    tex = np.concatenate([tex, pad], axis=0)
    k = {"top": 0, "left": 1, "bottom": 2, "right": 3}[header]
    return np.ascontiguousarray(np.rot90(tex, k))


# ---------------------------------------------------------------
#  扇轮：一圈细长色条，围着同一个圆心铺开，外端带白色卡头
# ---------------------------------------------------------------
FAN_COLOR_OUTER = 0.90   # 色条外沿（不含卡头）半径 / 贴图半径


def fan_texture(radius: int, n_strips: int, font_path: str, seed: int) -> np.ndarray:
    """返回以圆心为中心、边长 2*radius 的方形贴图；色条外沿约在 FAN_COLOR_OUTER*radius。"""
    rng = np.random.default_rng(seed)
    S = 2 * radius
    canvas = np.zeros((S, S, 4), np.float32)
    strip_w = int(2 * np.pi * radius / n_strips * 1.25)   # 相邻条略重叠
    strip_len = int(radius * 0.93)
    head = int(radius * (1.0 - FAN_COLOR_OUTER)) - 4
    font = _font(font_path, max(9, int(strip_w * 0.13)))

    for i in range(n_strips):
        hue = (i / n_strips) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.78, 0.93)
        hx = "#{:02X}{:02X}{:02X}".format(int(r * 255), int(g * 255), int(b * 255))
        # 竖着画一条：上端卡头，下端朝圆心
        rgb = np.empty((strip_len, strip_w, 3), np.float32)
        rgb[:head] = PAPER
        rgb[head:] = (r, g, b)
        rgb *= _grain(strip_len, strip_w, rng, 0.015)
        txt = Image.new("L", (strip_w, head), 0)
        ImageDraw.Draw(txt).text((int(strip_w * 0.12), int(head * 0.25)), hx, font=font, fill=255)
        ink = np.asarray(txt, np.float32)[..., None] / 255.0
        rgb[:head] = rgb[:head] * (1 - ink) + 0.12 * ink
        rgb[:, :2] *= 0.85                       # 左边缘一道暗线，叠起来看得出一张张
        strip = _premul(np.clip(rgb, 0, 1), np.ones((strip_len, strip_w), np.float32))

        # 放到圆心正上方，再绕圆心转到第 i 个角度
        tile = np.zeros_like(canvas)
        x0 = radius - strip_w // 2
        tile[radius - (radius - 4): radius - (radius - 4) + strip_len, x0:x0 + strip_w] = strip
        ang = -i * 360.0 / n_strips
        M = _rot_about(radius, radius, ang)
        tile = cv2.warpAffine(tile, M, (S, S), flags=cv2.INTER_LINEAR)
        canvas = tile + canvas * (1 - tile[..., 3:4])   # 后画的压在上面
    return canvas


def _rot_about(cx: float, cy: float, deg: float) -> np.ndarray:
    return cv2.getRotationMatrix2D((cx, cy), deg, 1.0)
