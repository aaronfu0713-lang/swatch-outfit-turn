"""
================================================================
 缓动曲线：输入 0..1，输出 0..1（back 类会略冲出再回来）
================================================================
"""
from __future__ import annotations

import math


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else 1.0 if x > 1.0 else x


def smoothstep(x: float) -> float:
    x = clamp01(x)
    return x * x * (3.0 - 2.0 * x)


def out_cubic(x: float) -> float:
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 3


def in_cubic(x: float) -> float:
    x = clamp01(x)
    return x ** 3


def out_quint(x: float) -> float:
    x = clamp01(x)
    return 1.0 - (1.0 - x) ** 5


def in_out_sine(x: float) -> float:
    x = clamp01(x)
    return 0.5 - 0.5 * math.cos(math.pi * x)


def out_back(x: float, s: float = 1.4) -> float:
    """落位时轻轻冲过头再回来。"""
    x = clamp01(x) - 1.0
    return 1.0 + (s + 1.0) * x ** 3 + s * x ** 2


def beat_pulse(phase: float, decay: float = 7.0) -> float:
    """每拍开头一下的脉冲，phase = 拍内位置 0..1。"""
    return math.exp(-decay * (phase % 1.0))
