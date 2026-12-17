"""
================================================================
 测量第 0 步：把参考视频每一帧的人抠出来（存成 1/4 尺寸灰度 PNG）
   uv run python measure/person_masks.py <参考视频> <输出目录> [--scale 0.25]
================================================================
"""
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from swatchspin.matting import Matter


def frames(path: str, w: int, h: int):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n:
            break
        yield np.frombuffer(b, np.uint8).reshape(h, w, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("out")
    ap.add_argument("--scale", type=float, default=0.25)
    a = ap.parse_args()
    w, h = map(int, subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                             "stream=width,height", "-of", "csv=p=0", a.video]).decode().split(",")[:2])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m = Matter()
    sw, sh = int(w * a.scale), int(h * a.scale)
    for i, rgb in enumerate(frames(a.video, w, h)):
        dst = out / f"{i:04d}.png"
        if dst.exists():
            continue
        small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        al = m.alpha(cv2.resize(rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA))
        al = cv2.resize(al, (sw, sh), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(dst), (al * 255 + 0.5).astype(np.uint8))
        if i % 50 == 0:
            print(f"{i}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
