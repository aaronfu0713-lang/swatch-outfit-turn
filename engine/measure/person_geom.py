"""
================================================================
 测量：参考视频里人的头顶、脚底、头宽、中线（原片像素）
   用于开场人物缩放和头顶位置
   uv run python measure/person_geom.py data/ref_person data/person_geom_raw.npy 671 1920 3840
================================================================
"""
import sys

import numpy as np

sys.path.insert(0, "measure")
from cards import load_person  # noqa: E402


def main():
    d, out, n, W, H = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
    h, w = H // 4, W // 4                       # 遮罩是 1/4 尺寸
    P = load_person(d, n, (h, w))
    rows = []
    for i in range(n):
        m = P[i] > 0.5
        ys, xs = np.nonzero(m)
        top, bot = ys.min(), ys.max()
        band = m[top + int(0.025 * h): top + int(0.045 * h)]
        hx = np.nonzero(band.any(0))[0]
        rows.append((i, top * 4, bot * 4, (hx.max() - hx.min()) * 4 if len(hx) else 0, xs.mean() * 4))
    np.save(out, np.array(rows, float))


if __name__ == "__main__":
    main()
