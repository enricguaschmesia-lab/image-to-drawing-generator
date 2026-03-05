from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable

import numpy as np
from skimage.color import lab2rgb

from imdraw.core.config import PaletteConfig, PipelineConfig
from imdraw.modules import palette, preprocess, segments, stylize, texture

ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class EngineResult:
    rgb: np.ndarray
    alpha: np.ndarray | None
    selected_k: int
    original_size: tuple[int, int]
    working_size: tuple[int, int]
    timings: dict[str, float]


class ImageToDrawingEngine:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.config.validate()

    def _emit(self, callback: ProgressCallback | None, stage: str) -> None:
        if callback:
            callback(stage)

    def process_arrays(
        self,
        rgb: np.ndarray,
        alpha: np.ndarray | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> EngineResult:
        np.random.seed(self.config.seed)
        timings: dict[str, float] = {}

        t0 = perf_counter()
        rgb_work, alpha_work, resize_state = preprocess.resize_for_processing(rgb, alpha, self.config.resize)
        smooth_rgb = preprocess.apply_preprocess(rgb_work, self.config.preprocess)
        timings["smoothing"] = perf_counter() - t0
        self._emit(progress_callback, "Smoothing...")

        t1 = perf_counter()
        labels = segments.compute_superpixels(smooth_rgb, self.config.segmentation)
        lab, seg_mean_lab, _ = segments.segment_mean_lab(smooth_rgb, labels)
        timings["segmenting"] = perf_counter() - t1
        self._emit(progress_callback, "Segmenting...")

        t2 = perf_counter()
        selected_k = self._resolve_k(seg_mean_lab)
        fit = palette.fit_palette(
            seg_mean_lab=seg_mean_lab,
            cfg=PaletteConfig(
                k=selected_k,
                auto_k=False,
                kmin=self.config.palette.kmin,
                kmax=self.config.palette.kmax,
                kstep=self.config.palette.kstep,
                batch_size=self.config.palette.batch_size,
                max_iter=self.config.palette.max_iter,
                n_init=self.config.palette.n_init,
            ),
            random_state=self.config.seed,
        )
        lab_q = palette.reconstruct_lab_image(labels, fit)
        rgb_q = (lab2rgb(lab_q) * 255.0).clip(0, 255).astype(np.uint8)
        timings["painting"] = perf_counter() - t2
        self._emit(progress_callback, "Painting...")

        t3 = perf_counter()
        rgb_q = stylize.apply_stylization(rgb_q, smooth_rgb, self.config.stylize)
        rgb_q = texture.apply_texture(rgb_q, strength=0.0, seed=self.config.seed)
        rgb_out, alpha_out = preprocess.upscale_to_original(rgb_q, alpha_work, resize_state, self.config.resize)
        timings["finalizing"] = perf_counter() - t3
        self._emit(progress_callback, "Finalizing...")

        return EngineResult(
            rgb=rgb_out,
            alpha=alpha_out,
            selected_k=selected_k,
            original_size=resize_state.original_size,
            working_size=resize_state.working_size,
            timings=timings,
        )

    def _resolve_k(self, seg_mean_lab: np.ndarray) -> int:
        if self.config.palette.auto_k or self.config.palette.k <= 0:
            return palette.select_k_bic(seg_mean_lab, self.config.palette, random_state=self.config.seed)
        return max(2, min(int(self.config.palette.k), int(seg_mean_lab.shape[0])))

