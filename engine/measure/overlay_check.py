"""
================================================================
 检查：把量到的卡框画回参考视频上（1/4 尺寸）
   uv run python measure/overlay_check.py ref/reference.mp4 data/cards.json out/cards_check.mp4
================================================================
"""
import json
import math
import subprocess
import sys

import cv2
import numpy as np


def corners(cx, cy, deg, w, h):
    r = math.radians(deg); c, s = math.cos(r), math.sin(r)
    pts = []
    for u, v in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        pts.append((cx + u * c - v * s, cy + u * s + v * c))
    return np.array(pts, np.float32)


def main():
    vid, js, out = sys.argv[1:4]
    d = json.load(open(js))
    W, H = d["width"] // 4, d["height"] // 4
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", vid, "-vf", f"scale={W}:{H}", "-f", "rawvideo",
                          "-pix_fmt", "bgr24", "-"], capture_output=True).stdout
    fr = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3).copy()
    for c in d["cards"]:
        col = tuple(int(c["rgb_hex"][i:i + 2], 16) for i in (5, 3, 1))
        for f, (cx, cy, deg, s) in c["track"].items():
            p = corners(cx / 4, cy / 4, deg, c["w"] / 4 * s, c["h"] / 4 * s)
            img = fr[int(f)]
            cv2.polylines(img, [p.astype(np.int32)], True, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.polylines(img, [p.astype(np.int32)], True, col, 2, cv2.LINE_AA)
            # 卡头那一边画粗线
            k = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}[c["header"]]
            cv2.line(img, tuple(p[k[0]].astype(int)), tuple(p[k[1]].astype(int)), (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(img, f"L{c['look']+1}{c['slot']}", tuple(p.mean(0).astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    for i, img in enumerate(fr):
        cv2.putText(img, f"f{i}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
                            "-r", "59.94", "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out],
                           stdin=subprocess.PIPE)
    enc.stdin.write(fr.tobytes()); enc.stdin.close(); enc.wait()


if __name__ == "__main__":
    main()
