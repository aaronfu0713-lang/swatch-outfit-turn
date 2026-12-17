"""
================================================================
 抠人：调用开源 BiRefNet（MIT，Hugging Face: ZhengPeng7/BiRefNet_HR-matting）
 输入 RGB uint8，输出与输入同尺寸的 alpha（float32 0..1）。
================================================================
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

MODEL_ID = "ZhengPeng7/BiRefNet_HR-matting"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Matter:
    def __init__(self, infer_res: int = 1024, device: torch.device | None = None):
        from transformers import AutoModelForImageSegmentation
        self.dev = device or pick_device()
        self.res = infer_res - infer_res % 32
        self.dtype = torch.float16 if self.dev.type in ("cuda", "mps") else torch.float32
        m = AutoModelForImageSegmentation.from_pretrained(MODEL_ID, trust_remote_code=True)
        self.model = m.to(self.dev, self.dtype).eval()

    @torch.inference_mode()
    def alpha(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0
        x = F.interpolate(x, size=(self.res, self.res), mode="bilinear", align_corners=False)
        x = ((x - _MEAN) / _STD).to(self.dev, self.dtype)
        y = self.model(x)[-1].sigmoid().float()
        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        return y[0, 0].clamp(0, 1).cpu().numpy()
