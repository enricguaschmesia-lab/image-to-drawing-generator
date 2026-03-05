from __future__ import annotations

import numpy as np


def apply_texture(rgb_uint8: np.ndarray, strength: float = 0.0, seed: int = 0) -> np.ndarray:
    """
    Step 2 keeps texture disabled by default.
    This hook exists so Step 3 can add validated texture models without changing the engine API.
    """
    if strength <= 0:
        return rgb_uint8
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=255.0 * strength * 0.03, size=rgb_uint8.shape)
    out = rgb_uint8.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)

