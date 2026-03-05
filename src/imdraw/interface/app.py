from __future__ import annotations

import subprocess
import sys
import os
from pathlib import Path
from typing import Callable

import numpy as np

from imdraw.core.config import PaletteConfig, PipelineConfig, PreprocessConfig, ResizeConfig, SegmentationConfig, StylizeConfig
from imdraw.core.engine import ImageToDrawingEngine

ProgressCallback = Callable[[str], None]


def build_ui_config(
    *,
    seed: int,
    k: int,
    auto_k: bool,
    kmin: int,
    kmax: int,
    kstep: int,
    segments: int,
    compactness: float,
    slic_sigma: float,
    bilateral_sigma_color: float,
    bilateral_sigma_spatial: float,
    tv_weight: float,
    median_radius: int,
    add_edges: bool,
    edge_mode: str,
    edge_sigma: float,
    edge_strength: float,
    edge_dilation_radius: int,
    processing_scale: float,
    processing_max_side: int,
) -> PipelineConfig:
    max_side = processing_max_side if processing_max_side > 0 else None
    return PipelineConfig(
        seed=seed,
        preserve_alpha=True,
        resize=ResizeConfig(
            processing_scale=processing_scale,
            processing_max_side=max_side,
            upscale_back_to_original=True,
            resample_method="bicubic",
        ),
        preprocess=PreprocessConfig(
            bilateral_sigma_color=bilateral_sigma_color,
            bilateral_sigma_spatial=bilateral_sigma_spatial,
            tv_weight=tv_weight,
        ),
        segmentation=SegmentationConfig(
            n_segments=segments,
            compactness=compactness,
            slic_sigma=slic_sigma,
            enforce_connectivity=True,
        ),
        palette=PaletteConfig(
            k=k,
            auto_k=auto_k,
            kmin=kmin,
            kmax=kmax,
            kstep=kstep,
            batch_size=4096,
            max_iter=200,
            n_init="auto",
        ),
        stylize=StylizeConfig(
            median_radius=median_radius,
            add_edges=add_edges,
            edge_mode=edge_mode,  # type: ignore[arg-type]
            edge_sigma=edge_sigma,
            edge_strength=edge_strength,
            edge_dilation_radius=edge_dilation_radius,
            sobel_percentile=75.0,
        ),
    )


def process_for_ui(image: np.ndarray, cfg: PipelineConfig, progress_callback: ProgressCallback | None = None) -> tuple[np.ndarray, dict[str, float], int]:
    engine = ImageToDrawingEngine(cfg)
    result = engine.process_arrays(image.astype(np.uint8), progress_callback=progress_callback)
    return result.rgb, result.timings, result.selected_k


def launch(host: str = "127.0.0.1", port: int = 7860) -> None:
    script = Path(__file__).with_name("streamlit_app.py")
    if not script.exists():
        raise RuntimeError(f"Streamlit UI script not found: {script}")

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(script),
        "--server.address",
        host,
        "--server.port",
        str(port),
        "--browser.gatherUsageStats",
        "false",
        "--server.headless",
        "true",
    ]
    env = os.environ.copy()
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    try:
        subprocess.run(cmd, check=False, env=env)
    except Exception as exc:
        raise RuntimeError("Unable to launch Streamlit UI. Ensure streamlit is installed.") from exc
