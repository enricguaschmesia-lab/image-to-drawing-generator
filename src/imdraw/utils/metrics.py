from __future__ import annotations

import numpy as np
from skimage.color import rgb2gray
from skimage.filters import sobel


def edge_strength_score(rgb_uint8: np.ndarray) -> float:
    gray = rgb2gray(rgb_uint8.astype(np.float32) / 255.0)
    return float(sobel(gray).mean())

