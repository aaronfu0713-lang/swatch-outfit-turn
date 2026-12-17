"""
================================================================
 动作编排：任意时刻每张大色卡在哪、转多少度
----------------------------------------------------------------
 我们自己的编排（不取自任何现成视频）：
   - 每套三张卡从画面下方依次升上来，下面那张先到、最上面那张
     正好踩在落位的那一拍上，落位时轻轻冲过头再回来。
   - 停留时随拍子轻微呼吸、缓慢漂动。
   - 换下一套时，旧卡从上往下依次升出画面上方，最下面那张最后离开，
     人身上的颜色跟着它的下边缘一路往上褪回黑白；短暂停顿后，
     新卡从下方升上来，颜色再从下往上铺满——灰 → 彩 → 灰 → 彩。
   - 奇数套整体左右镜像，避免四套一个样。
================================================================
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import Show
from . import easing as ez

# ---------------------------------------------------------------
#  编排常量（单位：拍 / 画面比例）
# ---------------------------------------------------------------
CARD_SIZE = 0.44          # 卡边长 / 画面宽
ENTER_BEATS = 0.75        # 升上来用多久
LAND_STAGGER = 0.07       # 三张卡落位的间隔（下 → 中 → 上）
EXIT_BEATS = 0.85         # 升出去用多久
EXIT_LEAD = 2.00          # 下一套落位前多少拍，旧卡开始离开（先走完，人褪回黑白，新卡再上来）
EXIT_STAGGER = 0.11       # 三张卡离开的间隔（上 → 中 → 下）
DRIFT_DEG = 0.9           # 停留时的漂动角度
DRIFT_PX = 0.004          # 停留时的上下漂动（画面高比例）
BREATHE = 0.012           # 每拍呼吸的放大量

# 三个卡位：(x, y, 角度)，x/y 为画面比例；0=上 1=中 2=下
SLOTS: tuple[tuple[float, float, float], ...] = (
    (0.555, 0.305, -11.0),
    (0.455, 0.505, 7.5),
    (0.540, 0.705, -4.0),
)


@dataclass(frozen=True)
class CardPose:
    look: int
    slot: int
    cx: float      # 像素
    cy: float
    angle: float   # 度，逆时针为正
    scale: float


# ---------------------------------------------------------------
#  单张卡的时间表
# ---------------------------------------------------------------
def _slot_px(show: Show, look: int, slot: int) -> tuple[float, float, float, float]:
    """返回卡位像素坐标、角度，以及左右方向（镜像套为 -1）。"""
    x, y, a = SLOTS[slot]
    side = 1.0 if look % 2 == 0 else -1.0
    if side < 0:
        x, a = 1.0 - x, -a
    return x * show.width, y * show.height, a, side


def _land_time(show: Show, look: int, slot: int) -> float:
    return show.land_beat(look) - (2 - slot) * LAND_STAGGER


def _exit_start(show: Show, look: int, slot: int) -> float | None:
    if look >= len(show.looks) - 1:
        return None
    return show.land_beat(look + 1) - EXIT_LEAD + slot * EXIT_STAGGER


def card_pose(show: Show, look: int, slot: int, beat: float) -> CardPose | None:
    """某一拍时这张卡的姿态；不在画面里返回 None。"""
    sx, sy, sa, side = _slot_px(show, look, slot)
    size = CARD_SIZE * show.width
    t_land = _land_time(show, look, slot)
    t_in = t_land - ENTER_BEATS
    t_out = _exit_start(show, look, slot)

    if beat < t_in:
        return None
    if t_out is not None and beat > t_out + EXIT_BEATS:
        return None

    # 停留：漂动 + 呼吸
    drift = math.sin(2 * math.pi * (beat / 4.0) + slot * 1.7)
    cx, cy = sx, sy + DRIFT_PX * show.height * drift
    ang = sa + DRIFT_DEG * math.sin(2 * math.pi * (beat / 3.0) + slot)
    scale = 1.0 + BREATHE * ez.beat_pulse(beat) * (beat >= t_land)

    # 升上来
    if beat < t_land:
        u = (beat - t_in) / ENTER_BEATS
        fy, fx, fa = ez.out_cubic(u), ez.out_quint(u), ez.out_back(u, 1.3)
        y0 = show.height + 0.62 * size + slot * 0.10 * show.height
        x0 = sx + side * 0.07 * show.width
        a0 = sa + side * 26.0
        cx = x0 + (cx - x0) * fx
        cy = y0 + (cy - y0) * fy
        ang = a0 + (ang - a0) * fa

    # 升出去
    if t_out is not None and beat > t_out:
        u = (beat - t_out) / EXIT_BEATS
        k = ez.clamp01(u) ** 2.2
        y1 = -0.62 * size - (2 - slot) * 0.08 * show.height
        cx = cx + (-side * 0.05 * show.width) * ez.in_out_sine(u)
        cy = cy + (y1 - cy) * k
        ang = ang + (-side * 20.0) * ez.in_out_sine(u)

    return CardPose(look, slot, cx, cy, ang, scale)


def poses_at(show: Show, beat: float) -> list[CardPose]:
    """这一拍画面里所有卡，按绘制顺序（先画的在下面）。"""
    out: list[CardPose] = []
    for look in range(len(show.looks)):
        # 同一套里下面的卡先画，上面的卡压在上面
        for slot in (2, 1, 0):
            p = card_pose(show, look, slot, beat)
            if p is not None:
                out.append(p)
    return out
