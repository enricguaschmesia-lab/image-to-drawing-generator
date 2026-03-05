from __future__ import annotations

import numpy as np
from skimage.color import rgb2lab
from skimage.segmentation import slic

from imdraw.core.config import SegmentationConfig


def compute_superpixels(rgb_float: np.ndarray, cfg: SegmentationConfig) -> np.ndarray:
    labels = slic(
        rgb_float,
        n_segments=int(cfg.n_segments),
        compactness=float(cfg.compactness),
        sigma=float(cfg.slic_sigma),
        start_label=0,
        channel_axis=-1,
        convert2lab=True,
        enforce_connectivity=cfg.enforce_connectivity,
    )
    return labels.astype(np.int32, copy=False)


def segment_mean_lab(rgb_float: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lab = rgb2lab(rgb_float).astype(np.float32, copy=False)
    num_segments = int(labels.max()) + 1
    flat_labels = labels.ravel()
    counts = np.bincount(flat_labels, minlength=num_segments).astype(np.float32)
    counts = np.maximum(counts, 1.0)

    means = np.zeros((num_segments, 3), dtype=np.float32)
    for c in range(3):
        channel_sums = np.bincount(flat_labels, weights=lab[..., c].ravel(), minlength=num_segments)
        means[:, c] = channel_sums / counts

    return lab, means, counts

