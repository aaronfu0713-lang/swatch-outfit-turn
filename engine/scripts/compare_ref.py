"""
================================================================
 对照：左参考视频、右我们按测量数据渲的背景（含扇轮），半尺寸
   uv run python scripts/compare_ref.py config/my.json 参考视频.mp4 out/compare.mp4
================================================================
"""
import subprocess
import sys

import cv2
import numpy as np

from swatchspin.config import load_show
from swatchspin.motion import MeasuredMotion
from swatchspin.scene import Scene


def main():
    cfg, ref, out = sys.argv[1:4]
    show = load_show(cfg)
    sc = Scene(show, MeasuredMotion(show.motion))
    w, h = show.width // 2, show.height // 2
    rd = subprocess.Popen(["ffmpeg", "-v", "error", "-i", ref, "-vf", f"scale={w}:{h}", "-f", "rawvideo",
                           "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2*w}x{h}",
                            "-r", str(show.fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", out],
                           stdin=subprocess.PIPE)
    for fi in range(sc.n_frames):
        b = rd.stdout.read(w * h * 3)
        if len(b) < w * h * 3:
            break
        L = sc.frame(fi)
        img = L.back * (1 - L.fan[..., 3:4]) + L.fan[..., :3]
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        img = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
        enc.stdin.write(np.concatenate([np.frombuffer(b, np.uint8).reshape(h, w, 3), img], 1).tobytes())
        if fi % 100 == 0:
            print(fi, file=sys.stderr, flush=True)
    enc.stdin.close(); enc.wait()


if __name__ == "__main__":
    main()
