"""
================================================================
 只重算素材定标（不重新抠图）：读已存的 RGBA 帧
   uv run python scripts/recalibrate_clips.py data/clips/L1 data/clips/L2 ...
================================================================
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from swatchspin.person import _silhouette, calibrate_turn


def main():
    for d in map(Path, sys.argv[1:]):
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        sil = []
        for i in range(meta["n"]):
            a = cv2.imread(str(d / f"{i:04d}.png"), cv2.IMREAD_UNCHANGED)[..., 3].astype(np.float32) / 255
            sil.append(_silhouette(a, meta["boxes"][i], meta["foot"][i], meta["head_top"][i]))
        meta["deg_per_frame"], meta["deg_offset"] = calibrate_turn(sil)
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        print(f"{d.name}: 每帧 {meta['deg_per_frame']:.3f}°，一圈 {360 / meta['deg_per_frame']:.0f} 帧")


if __name__ == "__main__":
    main()
