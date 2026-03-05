from __future__ import annotations

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import canny
from skimage.filters import sobel
from skimage.filters.rank import median as rank_median
from skimage.morphology import dilation, disk

from imdraw.core.config import StylizeConfig


def _rank_median_compat(channel_u8: np.ndarray, radius: int) -> np.ndarray:
    fp = disk(radius)
    try:
        return rank_median(channel_u8, footprint=fp)
    except TypeError:
        return rank_median(channel_u8, selem=fp)


def median_per_channel(rgb_uint8: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return rgb_uint8
    out = np.empty_like(rgb_uint8)
    out[..., 0] = _rank_median_compat(rgb_uint8[..., 0], radius)
    out[..., 1] = _rank_median_compat(rgb_uint8[..., 1], radius)
    out[..., 2] = _rank_median_compat(rgb_uint8[..., 2], radius)
    return out


def detect_edges(rgb_float: np.ndarray, cfg: StylizeConfig) -> np.ndarray:
    gray = rgb2gray(rgb_float)
    if cfg.edge_mode == "sobel":
        sob = sobel(gray)
        thr = np.percentile(sob, cfg.sobel_percentile)
        edges = sob > thr
    else:
        edges = canny(gray, sigma=cfg.edge_sigma)

    if cfg.edge_dilation_radius > 0:
        edges = dilation(edges, disk(cfg.edge_dilation_radius))
    return edges


def overlay_edges(rgb_uint8: np.ndarray, edges: np.ndarray, strength: float) -> np.ndarray:
    out = rgb_uint8.astype(np.float32, copy=True)
    darken = 1.0 - 0.7 * strength
    out[edges] *= darken
    return out.clip(0, 255).astype(np.uint8)


def apply_stylization(rgb_uint8: np.ndarray, preprocessed_rgb_float: np.ndarray, cfg: StylizeConfig) -> np.ndarray:
    out = rgb_uint8
    if cfg.median_radius > 0:
        out = median_per_channel(out, cfg.median_radius)
    if cfg.add_edges:
        edges = detect_edges(preprocessed_rgb_float, cfg)
        out = overlay_edges(out, edges, cfg.edge_strength)
    return out

