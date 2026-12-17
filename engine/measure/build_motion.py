"""
================================================================
 测量最后一步：把各项测量合成一份动作数据 data/motion.json
   坐标统一成参考视频画面的比例（0..1，x 按宽、y 按高），渲染时乘输出尺寸
   uv run python measure/build_motion.py
================================================================
"""
import json

import numpy as np

cards = json.load(open("data/cards_clean.json"))
fan = json.load(open("data/fan.json"))
turn = json.load(open("data/person_turn.json"))
geom = np.load("data/person_geom_raw.npy")      # 帧, 头顶y, 脚底y, 头宽, 中线x（原片像素）
W, H, n = cards["width"], cards["height"], cards["frames"]

# 人：头顶钉住；身高 = 脚底 - 头顶（脚出画的帧不可信，用后面的比例外推）
top = float(np.median(geom[150:, 1]))
height_ref = float(np.median(geom[150:, 2] - geom[150:, 1]))
scale = (geom[:, 2] - geom[:, 1]) / height_ref
ok = geom[:, 2] < H - 8
first_ok = int(np.argmax(ok))
if first_ok > 0:                                  # 开头脚出画：按前几帧的缩小速度往回外推
    k = np.polyfit(np.arange(first_ok, first_ok + 12), scale[first_ok:first_ok + 12], 2)
    scale[:first_ok] = np.polyval(k, np.arange(first_ok))
scale[150:] = 1.0
scale = np.convolve(np.pad(scale, 2, mode="edge"), np.ones(5) / 5, mode="valid")
# 头顶逐帧：抠图边缘会抖，取 9 帧中值再平滑；停住后用中位数
from scipy.ndimage import median_filter  # noqa: E402
tops = median_filter(geom[:, 1], size=9, mode="nearest")
tops = np.convolve(np.pad(tops, 3, mode="edge"), np.ones(7) / 7, mode="valid")
tops[150:] = top

looks = sorted({c["look"] for c in cards["cards"]})
swap = [min(c["visible"][0] for c in cards["cards"] if c["look"] == lk) for lk in looks]

out = {
    "source": {"width": W, "height": H, "fps": 60000 / 1001, "frames": n},
    "cards": [{
        "look": c["look"], "slot": c["slot"], "ref_hex": c["rgb_hex"], "header": c["header"],
        "w": c["w"] / W, "h": c["h"] / W,
        "track": {f: [p[0] / W, p[1] / H, p[2]] for f, p in c["track"].items()},
    } for c in cards["cards"]],
    "fan": {"fields": ["cx", "cy", "radius_over_w", "rot_deg"],
            "pose": [[p[0] / W, p[1] / H, p[2] / W, p[3]] for p in fan["pose"]]},
    "person": {
        "yaw_deg": turn["yaw"],
        "head_top": [round(float(t) / H, 5) for t in tops],
        "height": height_ref / H,
        "scale": [round(float(s), 4) for s in scale],
        "swap_frames": swap,
    },
}
json.dump(out, open("data/motion.json", "w"))
print("换装帧", swap, " 头顶", round(top / H, 4), " 身高", round(height_ref / H, 4),
      " 开场缩放", [round(float(s), 2) for s in scale[:70:10]])
