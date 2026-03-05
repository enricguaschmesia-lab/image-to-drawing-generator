from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from skimage.restoration import denoise_bilateral, denoise_tv_chambolle
from skimage.util import img_as_float32

from imdraw.core.config import PreprocessConfig, ResizeConfig
from imdraw.utils.io import deterministic_resize


@dataclass(frozen=True)
class ResizeState:
    original_size: tuple[int, int]
    working_size: tuple[int, int]
    scale_factor: float


def compute_effective_scale(height: int, width: int, cfg: ResizeConfig) -> float:
    scale = float(cfg.processing_scale)
    if cfg.processing_max_side:
        longest_side = max(height, width)
        if longest_side > cfg.processing_max_side:
            scale *= cfg.processing_max_side / float(longest_side)
    return min(scale, 1.0)


def resize_for_processing(rgb: np.ndarray, alpha: np.ndarray | None, cfg: ResizeConfig) -> tuple[np.ndarray, np.ndarray | None, ResizeState]:
    h0, w0 = rgb.shape[:2]
    scale = compute_effective_scale(h0, w0, cfg)
    if scale == 1.0:
        state = ResizeState(original_size=(h0, w0), working_size=(h0, w0), scale_factor=1.0)
        return rgb, alpha, state

    new_w = max(1, int(round(w0 * scale)))
    new_h = max(1, int(round(h0 * scale)))
    rgb_small = deterministic_resize(rgb, (new_w, new_h), method=cfg.resample_method)
    alpha_small = None
    if alpha is not None:
        alpha_small = deterministic_resize(alpha, (new_w, new_h), method="nearest")

    state = ResizeState(original_size=(h0, w0), working_size=(new_h, new_w), scale_factor=scale)
    return rgb_small, alpha_small, state


def upscale_to_original(rgb: np.ndarray, alpha: np.ndarray | None, state: ResizeState, cfg: ResizeConfig) -> tuple[np.ndarray, np.ndarray | None]:
    if not cfg.upscale_back_to_original:
        return rgb, alpha
    h0, w0 = state.original_size
    h, w = rgb.shape[:2]
    if (h, w) == (h0, w0):
        return rgb, alpha
    rgb_up = deterministic_resize(rgb, (w0, h0), method=cfg.resample_method)
    alpha_up = None
    if alpha is not None:
        alpha_up = deterministic_resize(alpha, (w0, h0), method="nearest")
    return rgb_up, alpha_up


def apply_preprocess(rgb_uint8: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    rgb_f = img_as_float32(rgb_uint8)
    smooth = denoise_bilateral(
        rgb_f,
        sigma_color=cfg.bilateral_sigma_color,
        sigma_spatial=cfg.bilateral_sigma_spatial,
        channel_axis=-1,
    )
    if cfg.tv_weight > 0:
        smooth = denoise_tv_chambolle(smooth, weight=cfg.tv_weight, channel_axis=-1)
    return smooth.astype(np.float32, copy=False)

