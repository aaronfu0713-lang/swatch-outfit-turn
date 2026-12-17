"""
================================================================
 出片：按测量动作 + 四条转身素材合成
   uv run python scripts/render.py config/my.json data/clips out/render.mp4 [--compare 参考视频.mp4]
   --compare：左边并排放参考视频（半尺寸），用来对动作
================================================================
"""
import argparse
import subprocess
import sys

import cv2
import numpy as np

from swatchspin.composite import Compositor
from swatchspin.config import load_show
from swatchspin.motion import MeasuredMotion
from swatchspin.person import Turntable
from swatchspin.scene import Scene


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config"); ap.add_argument("clips"); ap.add_argument("out")
    ap.add_argument("--compare", default="")
    ap.add_argument("--frames", default="", help="只出这几帧的 PNG，逗号分隔")
    a = ap.parse_args()
    show = load_show(a.config)
    mo = MeasuredMotion(show.motion)
    clips = [Turntable(f"{a.clips}/L{i + 1}") for i in range(len(show.looks))]
    comp = Compositor(Scene(show, mo), mo, clips)
    W, H = show.width, show.height
    if a.frames:
        for fi in map(int, a.frames.split(",")):
            img = (comp.frame(fi) * 255 + 0.5).astype(np.uint8)
            cv2.imwrite(f"{a.out}_{fi:04d}.png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        return
    w, h = (W // 2, H // 2) if a.compare else (W, H)
    ow = 2 * w if a.compare else W
    rd = None
    if a.compare:
        rd = subprocess.Popen(["ffmpeg", "-v", "error", "-i", a.compare, "-vf",
                               f"scale={w}:-2,crop={w}:{h}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                              stdout=subprocess.PIPE)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{ow}x{h}",
                            "-r", "60000/1001", "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "medium",
                            "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    for fi, img in enumerate(comp.frames()):
        img = (img * 255 + 0.5).astype(np.uint8)
        if a.compare:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
            b = rd.stdout.read(w * h * 3)
            if len(b) < w * h * 3:
                break
            img = np.concatenate([np.frombuffer(b, np.uint8).reshape(h, w, 3), img], 1)
        enc.stdin.write(img.tobytes())
        if fi % 60 == 0:
            print(fi, file=sys.stderr, flush=True)
    enc.stdin.close(); enc.wait()
    if rd:
        rd.kill()


if __name__ == "__main__":
    main()
