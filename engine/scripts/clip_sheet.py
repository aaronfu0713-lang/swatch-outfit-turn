"""
================================================================
 素材检查：把预处理后的转身素材排成一张缩略图，每格标上算出来的角度
   用来确认：第 0 帧是正面；90° 附近脸朝画面左；180° 是背面
   uv run python scripts/clip_sheet.py data/clips out/clips_sheet.jpg
================================================================
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def main():
    root, out = Path(sys.argv[1]), sys.argv[2]
    rows = []
    for d in sorted(p for p in root.iterdir() if (p / "meta.json").exists()):
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        cells = []
        for f in range(0, m["n"], max(1, m["n"] // 15)):
            im = Image.open(d / f"{f:04d}.png").convert("RGBA")
            bg = Image.new("RGBA", im.size, "white"); bg.alpha_composite(im)
            bg = bg.convert("RGB"); bg.thumbnail((140, 300))
            c = Image.new("RGB", (140, 300), "white"); c.paste(bg, (0, 0))
            ImageDraw.Draw(c).text((3, 3), f"{d.name} {f}: {(m['deg_per_frame'] * f + m['deg_offset']) % 360:.0f}°",
                                   fill=(220, 0, 0))
            cells.append(np.asarray(c))
        rows.append(np.hstack(cells))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    Image.fromarray(np.vstack(rows)).save(out, quality=88)
    print(out)


if __name__ == "__main__":
    main()
