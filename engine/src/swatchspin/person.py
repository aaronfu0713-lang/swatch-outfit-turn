"""
================================================================
 人物：转身素材的预处理与按角度取帧
----------------------------------------------------------------
 预处理（prep_clip）：
   - 逐帧抠图，裁到人的包围盒，存 RGBA PNG（直通 alpha）
   - 量头顶、脚底、中线
   - 定标：素材约定第 0 帧正面、匀速转一圈；后半段和第 0 帧轮廓最像的帧 = 360°
 取帧（Turntable.sample）：
   - 给定角度，找左右相邻两帧，用光流把两帧各推一半再混合，得到中间角度
   - 按目标头顶、身高缩放摆放
================================================================
"""
from __future__ import annotations

import json
import math
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------------
#  元数据
# ---------------------------------------------------------------
@dataclass
class ClipMeta:
    n: int
    width: int
    height: int
    deg_per_frame: float
    deg_offset: float            # 角度 = deg_per_frame * i + deg_offset
    head_top: list[float]        # 每帧，素材像素
    foot: list[float]
    center_x: list[float]
    boxes: list[list[int]]       # 每帧裁剪框 x0,y0,x1,y1

    def yaw_of(self, i: float) -> float:
        return self.deg_per_frame * i + self.deg_offset


# ---------------------------------------------------------------
#  预处理
# ---------------------------------------------------------------
def _read_frames(path: str) -> tuple[np.ndarray, int, int]:
    w, h = map(int, subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                             "stream=width,height", "-of", "csv=p=0", path]).decode().split(",")[:2])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3), w, h


def _silhouette(a: np.ndarray, box: list[int], foot: float, top: float) -> np.ndarray:
    """把轮廓按头顶、脚底归一到 64×128，用来比两帧朝向像不像。"""
    x0, y0, x1, y1 = box
    full = np.zeros((int(foot) + 2, max(x1, 1)), np.float32)
    full[y0:y1, x0:x1] = a[: y1 - y0, : x1 - x0][: full.shape[0] - y0]
    xs = np.nonzero(full.max(0) > 0.5)[0]
    crop = full[int(top):int(foot) + 1, xs.min():xs.max() + 1]
    return cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)


def calibrate_turn(sil: list[np.ndarray]) -> tuple[float, float]:
    """素材约定：第 0 帧正面，按正常方向匀速转。
    后半段里和第 0 帧轮廓最像的那一帧 = 转满一圈，由此得到每帧角度。"""
    n = len(sil)
    d = [float(np.abs(sil[i] - sil[0]).mean()) for i in range(n)]
    j = int(np.argmin(d[n // 2:])) + n // 2
    return 360.0 / j, 0.0


def prep_clip(video: str, out_dir: str | Path, matter) -> ClipMeta:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    frames, w, h = _read_frames(video)
    tops, feet, cxs, boxes, sil = [], [], [], [], []
    for i, rgb in enumerate(frames):
        a = matter.alpha(rgb)
        ys, xs = np.nonzero(a > 0.5)
        top, foot = int(ys.min()), int(ys.max())
        x0, y0 = max(0, xs.min() - 40), max(0, top - 40)
        x1, y1 = min(w, xs.max() + 40), min(h, foot + 40)
        rgba = np.dstack([rgb[y0:y1, x0:x1], (a[y0:y1, x0:x1] * 255 + 0.5).astype(np.uint8)])
        cv2.imwrite(str(out / f"{i:04d}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        band = a[top + int(0.2 * (foot - top)): top + int(0.6 * (foot - top))] > 0.5
        cx = float(np.nonzero(band)[1].mean())
        tops.append(float(top)); feet.append(float(foot)); cxs.append(cx)
        boxes.append([int(x0), int(y0), int(x1), int(y1)])
        sil.append(_silhouette(a[y0:y1, x0:x1], boxes[-1], foot, top))
    a_, b_ = calibrate_turn(sil)
    meta = ClipMeta(len(frames), w, h, a_, b_, tops, feet, cxs, boxes)
    (out / "meta.json").write_text(json.dumps(asdict(meta)), encoding="utf-8")
    return meta


# ---------------------------------------------------------------
#  取帧
# ---------------------------------------------------------------
class Turntable:
    def __init__(self, d: str | Path):
        self.dir = Path(d)
        self.meta = ClipMeta(**json.loads((self.dir / "meta.json").read_text(encoding="utf-8")))
        m = self.meta
        # 素材只转了约一圈：取帧号与角度的映射（角度 mod 360）
        self.period = 360.0 / abs(m.deg_per_frame)
        self.height = float(np.median(np.array(m.foot) - np.array(m.head_top)))
        self._cache: dict[int, np.ndarray] = {}
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)

    # 读一帧，放回素材全画幅坐标，并按「头顶对齐、身高归一」稳定（直通 RGBA float）
    def _frame(self, i: int) -> np.ndarray:
        i = int(i) % self.meta.n
        if i in self._cache:
            return self._cache[i]
        m = self.meta
        bgra = cv2.imread(str(self.dir / f"{i:04d}.png"), cv2.IMREAD_UNCHANGED)
        rgba = cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255.0
        x0, y0, x1, y1 = m.boxes[i]
        full = np.zeros((m.height, m.width, 4), np.float32)
        full[y0:y1, x0:x1] = rgba
        # 稳定：这一帧的头顶/身高/中线 → 平均值
        hi = m.foot[i] - m.head_top[i]
        s = self.height / max(1.0, hi)
        tx = float(np.median(m.center_x)) - m.center_x[i] * s
        ty = float(np.median(m.head_top)) - m.head_top[i] * s
        M = np.float32([[s, 0, tx], [0, s, ty]])
        full = cv2.warpAffine(full, M, (m.width, m.height), flags=cv2.INTER_LINEAR)
        if len(self._cache) > 24:
            self._cache.pop(next(iter(self._cache)))
        self._cache[i] = full
        return full

    @property
    def anchor(self) -> tuple[float, float]:
        """稳定后每帧的中线 x 和头顶 y（素材像素）。"""
        return float(np.median(self.meta.center_x)), float(np.median(self.meta.head_top))

    def _locate(self, yaw: float) -> tuple[float, bool]:
        """角度 → (小数帧号, 是否镜像)。素材没转满一圈时，缺的角度用 -yaw 那一帧左右翻转顶上。"""
        m = self.meta
        last = m.n - 1
        f = ((yaw - m.deg_offset) / m.deg_per_frame) % self.period
        if f <= last:
            return f, False
        g = ((-yaw - m.deg_offset) / m.deg_per_frame) % self.period
        if g <= last:
            return g, True
        return (last if f - last < self.period - f else 0.0), False

    def _flip(self, rgba: np.ndarray) -> np.ndarray:
        cx = self.anchor[0]
        M = np.float32([[-1, 0, 2 * cx], [0, 1, 0]])
        return cv2.warpAffine(rgba, M, (rgba.shape[1], rgba.shape[0]), flags=cv2.INTER_LINEAR)

    def sample_nearest(self, yaw: float) -> np.ndarray:
        """最近一帧，不插值（运动模糊多次取样时用，够快）。"""
        f, mir = self._locate(yaw)
        A = self._frame(int(round(f)))
        return self._flip(A) if mir else A

    def sample(self, yaw: float) -> np.ndarray:
        """返回该角度的人（素材画幅，直通 RGBA float），相邻两帧光流插值。"""
        f, mir = self._locate(yaw)
        i0 = int(math.floor(f)); t = f - i0
        i1 = min(i0 + 1, self.meta.n - 1)
        A = self._frame(i0)
        if t < 0.02 or i1 == i0:
            out = A
        elif t > 0.98:
            out = self._frame(i1)
        else:
            out = self._flow_mix(A, self._frame(i1), t)
        return self._flip(out) if mir else out

    def _flow_mix(self, A: np.ndarray, B: np.ndarray, t: float) -> np.ndarray:
        """光流插中间帧：A 往前推 t，B 往回推 1-t，按 t 混合（预乘后混）。"""
        h, w = A.shape[:2]
        s = 0.5
        ga = cv2.cvtColor((A[..., :3] * A[..., 3:4] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        gb = cv2.cvtColor((B[..., :3] * B[..., 3:4] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
        ga, gb = cv2.resize(ga, None, fx=s, fy=s), cv2.resize(gb, None, fx=s, fy=s)
        fab = cv2.resize(self._dis.calc(ga, gb, None), (w, h)) / s
        fba = cv2.resize(self._dis.calc(gb, ga, None), (w, h)) / s
        gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        pa = np.dstack([A[..., :3] * A[..., 3:4], A[..., 3:4]])
        pb = np.dstack([B[..., :3] * B[..., 3:4], B[..., 3:4]])
        wa = cv2.remap(pa, gx - t * fba[..., 0], gy - t * fba[..., 1], cv2.INTER_LINEAR)
        wb = cv2.remap(pb, gx - (1 - t) * fab[..., 0], gy - (1 - t) * fab[..., 1], cv2.INTER_LINEAR)
        p = wa * (1 - t) + wb * t
        a = p[..., 3:4]
        rgb = np.where(a > 1e-4, p[..., :3] / np.maximum(a, 1e-4), 0)
        return np.dstack([rgb, a[..., 0]])
