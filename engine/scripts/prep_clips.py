"""
================================================================
 预处理四条转身素材：抠图、量位置、定角度
   uv run python scripts/prep_clips.py data/clips L1=素材1.mp4 L2=... L3=... L4=...
================================================================
"""
import sys

from swatchspin.matting import Matter
from swatchspin.person import prep_clip


def main():
    out = sys.argv[1]
    m = Matter()
    for arg in sys.argv[2:]:
        name, path = arg.split("=", 1)
        meta = prep_clip(path, f"{out}/{name}", m)
        print(f"{name}: {meta.n} 帧，每帧 {meta.deg_per_frame:+.2f}°，第 0 帧 {meta.deg_offset:.1f}°，"
              f"一圈 {360/abs(meta.deg_per_frame):.1f} 帧", flush=True)


if __name__ == "__main__":
    main()
