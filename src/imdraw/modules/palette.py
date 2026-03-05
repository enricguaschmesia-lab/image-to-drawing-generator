from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from imdraw.core.config import PaletteConfig


@dataclass(frozen=True)
class PaletteFit:
    k: int
    centers_lab: np.ndarray
    segment_palette_ids: np.ndarray
    inertia: float


def _safe_k(requested_k: int, n_samples: int) -> int:
    return max(2, min(int(requested_k), int(n_samples)))


def _bic_from_inertia(inertia: float, n_samples: int, k: int, dims: int = 3) -> float:
    sigma2 = max(inertia / (n_samples * dims), 1e-12)
    ll = -0.5 * n_samples * dims * (math.log(2 * math.pi * sigma2) + 1.0)
    p = k * dims + 1
    return -2.0 * ll + p * math.log(n_samples)


def fit_palette(seg_mean_lab: np.ndarray, cfg: PaletteConfig, random_state: int) -> PaletteFit:
    n_samples = seg_mean_lab.shape[0]
    req_k = cfg.k if cfg.k > 0 else cfg.kmax
    k = _safe_k(req_k, n_samples)
    kmeans = MiniBatchKMeans(
        n_clusters=k,
        init="k-means++",
        batch_size=cfg.batch_size,
        max_iter=cfg.max_iter,
        n_init=cfg.n_init,
        random_state=random_state,
    )
    segment_palette_ids = kmeans.fit_predict(seg_mean_lab)
    return PaletteFit(
        k=k,
        centers_lab=kmeans.cluster_centers_.astype(np.float32),
        segment_palette_ids=segment_palette_ids.astype(np.int32, copy=False),
        inertia=float(kmeans.inertia_),
    )


def select_k_bic(seg_mean_lab: np.ndarray, cfg: PaletteConfig, random_state: int) -> int:
    n_samples = seg_mean_lab.shape[0]
    best_k = _safe_k(cfg.kmin, n_samples)
    best_bic = float("inf")
    for k in range(cfg.kmin, cfg.kmax + 1, cfg.kstep):
        safe_k = _safe_k(k, n_samples)
        fit = fit_palette(
            seg_mean_lab,
            PaletteConfig(
                k=safe_k,
                auto_k=False,
                kmin=cfg.kmin,
                kmax=cfg.kmax,
                kstep=cfg.kstep,
                batch_size=cfg.batch_size,
                max_iter=cfg.max_iter,
                n_init=cfg.n_init,
            ),
            random_state=random_state,
        )
        bic = _bic_from_inertia(fit.inertia, n_samples=n_samples, k=safe_k, dims=3)
        if bic < best_bic:
            best_bic = bic
            best_k = safe_k
    return best_k


def reconstruct_lab_image(labels: np.ndarray, fit: PaletteFit) -> np.ndarray:
    centers_per_segment = fit.centers_lab[fit.segment_palette_ids]
    lab_q = centers_per_segment[labels]
    return lab_q.astype(np.float32, copy=False)

