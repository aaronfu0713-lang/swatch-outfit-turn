"""
================================================================
 配置：一条片子的全部可调参数（从 JSON 读入，强类型）
================================================================
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------
#  数据结构
# ---------------------------------------------------------------
@dataclass(frozen=True)
class Look:
    """一套穿搭：名字 + 三张大色卡的颜色（上、中、下三个卡位）。"""
    name: str
    colors: tuple[str, str, str]


@dataclass(frozen=True)
class Show:
    """整条片子。时间都以「拍」为单位，靠 bpm 换算成秒。"""
    looks: tuple[Look, ...]
    width: int = 1080
    height: int = 1920
    fps: float = 60.0
    bpm: float = 108.0
    first_beat_s: float = 0.0      # 音乐里第 0 拍落在第几秒
    intro_beats: float = 4.0       # 开场黑白转身多少拍后第一套色卡落位
    beats_per_look: float = 4.0    # 每套停留多少拍
    outro_beats: float = 0.0       # 最后一套落位后再停多少拍（0 = 停满 beats_per_look）
    font_path: str = ""            # 卡头文字字体；空则自动找系统字体
    seed: int = 7
    motion: str = ""               # 动作数据（测量出来的 motion.json）；空 = 用设计编排
    motion_blur_samples: int = 6   # 每帧子采样数（运动模糊）
    shutter: float = 0.5           # 快门占一帧的比例

    # ---- 派生量 ----
    @property
    def beat_s(self) -> float:
        return 60.0 / self.bpm

    @property
    def total_beats(self) -> float:
        tail = self.outro_beats or self.beats_per_look
        return self.intro_beats + self.beats_per_look * (len(self.looks) - 1) + tail

    @property
    def duration_s(self) -> float:
        return self.first_beat_s + self.total_beats * self.beat_s

    @property
    def n_frames(self) -> int:
        return int(round(self.duration_s * self.fps))

    def beat_at(self, t_s: float) -> float:
        """秒 → 拍。"""
        return (t_s - self.first_beat_s) / self.beat_s

    def land_beat(self, i: int) -> float:
        """第 i 套色卡落位的那一拍。"""
        return self.intro_beats + i * self.beats_per_look


# ---------------------------------------------------------------
#  读取
# ---------------------------------------------------------------
def load_show(path: str | Path) -> Show:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    looks = tuple(Look(name=lk["name"], colors=tuple(lk["colors"])) for lk in raw.pop("looks"))
    for lk in looks:
        if len(lk.colors) != 3:
            raise ValueError(f"{lk.name}: 每套要正好 3 个颜色")
    return Show(looks=looks, **raw)
