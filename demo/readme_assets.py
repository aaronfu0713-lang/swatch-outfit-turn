"""
================================================================
 从成片做 README 用的动图和关键帧拼图（需要 ffmpeg）
   python3 demo/readme_assets.py <成片.mp4> <输出目录>
   输出：demo.gif（整条，15 帧/秒，宽 320）、stills.jpg（四张关键帧排一行）
================================================================
"""
import subprocess
import sys
from pathlib import Path

STILLS = (30, 140, 200, 600)        # 开场黑白、色卡飞入、显色停住、最后一套
GIF_W, GIF_FPS = 320, 15


def main():
    src, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    pal = out / "_palette.png"
    # 动图：先按整段画面算调色板，再用它抖动，色卡的颜色不容易出色带
    base = f"fps={GIF_FPS},scale={GIF_W}:-2:flags=lanczos"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", f"{base},palettegen=max_colors=256:stats_mode=full",
                    str(pal)], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-i", str(pal), "-lavfi",
                    f"{base}[x];[x][1:v]paletteuse=dither=sierra2_4a", str(out / "demo.gif")], check=True)
    pal.unlink()
    # 关键帧：四张排一行，中间留白
    sel = "+".join(f"eq(n\\,{f})" for f in STILLS)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf",
                    f"select='{sel}',scale=360:-2,pad=iw+16:ih:8:0:white,tile={len(STILLS)}x1",
                    "-frames:v", "1", "-q:v", "3", str(out / "stills.jpg")], check=True)
    for p in ("demo.gif", "stills.jpg"):
        print(p, f"{(out / p).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
