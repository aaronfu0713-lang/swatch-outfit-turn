"""
================================================================
 测量：人的身体朝向（逐帧角度）
   来源是人工对着参考视频逐帧看标的关键角度（data/person_keys.json）。
   自动测（光流 + 脸部亮度）在快速转身的糊帧和接近正面的停住段都不可靠，
   所以以人工标注为准：相邻两点就近展开成连续角度，再保序三次插值到每一帧。
   uv run python measure/person_keys.py data/person_keys.json data/person_turn.json 671
================================================================
"""
import json
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator


def main():
    keys_p, out_p, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
    pts = sorted((int(f), float(a)) for f, a in json.load(open(keys_p, encoding="utf-8"))["keys"].items())
    fs, vs = [pts[0][0]], [pts[0][1]]
    for f, a in pts[1:]:
        d = (a - vs[-1] + 180.0) % 360.0 - 180.0      # 就近：-180..180
        fs.append(f); vs.append(vs[-1] + d)
    yaw = PchipInterpolator(fs, vs, extrapolate=True)(np.arange(n))
    json.dump({"frames": n, "yaw": [round(float(y), 2) for y in yaw]}, open(out_p, "w"))
    print(f"{len(pts)} 个关键点，{vs[0]:.0f}° → {vs[-1]:.0f}°，共转 {(vs[-1] - vs[0]) / 360:.2f} 圈")


if __name__ == "__main__":
    main()
