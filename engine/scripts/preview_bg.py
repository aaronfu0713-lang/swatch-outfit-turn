"""
================================================================
 预览：只渲背景动效（左）和上色遮罩（右），不需要人物素材
   uv run python scripts/preview_bg.py config/my.json out/bg.mp4 [--frames a:b] [--png 100,200]
================================================================
"""
import argparse
import subprocess
import sys

import cv2
import numpy as np

from swatchspin.config import load_show
from swatchspin.motion import MeasuredMotion
from swatchspin.scene import Scene
from swatchspin.textures import hex_rgb


def compose_preview(L, show) -> np.ndarray:
    # 左：背景 + 扇轮
    left = L.back * (1 - L.fan[..., 3:4]) + L.fan[..., :3]
    # 右：每套遮罩涂成那套第一张卡的颜色
    right = np.full_like(left, 0.95)
    for m, lk in zip(L.masks, show.looks):
        c = np.array(hex_rgb(lk.colors[0]), np.float32)
        right = right * (1 - m[..., None]) + c * m[..., None]
    img = np.concatenate([left, right], axis=1)
    img = cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("out")
    ap.add_argument("--frames", default="")
    ap.add_argument("--png", default="")
    a = ap.parse_args()
    show = load_show(a.config)
    sc = Scene(show, MeasuredMotion(show.motion) if show.motion else None)
    if a.png:
        for fi in map(int, a.png.split(",")):
            img = compose_preview(sc.frame(fi), show)
            cv2.imwrite(f"{a.out}_{fi:04d}.png", img[..., ::-1])
        return
    f0, f1 = (map(int, a.frames.split(":")) if a.frames else (0, sc.n_frames))
    h, w = show.height // 2 // 2 * 2, show.width // 2 * 2
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{w}x{h}", "-r", str(show.fps), "-i", "-", "-c:v", "libx264",
                            "-crf", "18", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    for fi in range(f0, f1):
        enc.stdin.write(compose_preview(sc.frame(fi), show).tobytes())
        if fi % 60 == 0:
            print(f"frame {fi}/{f1}", file=sys.stderr, flush=True)
    enc.stdin.close(); enc.wait()


if __name__ == "__main__":
    main()
