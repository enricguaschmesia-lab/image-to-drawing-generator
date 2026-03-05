from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from imdraw.core.config import PipelineConfig, balanced_defaults
from imdraw.core.engine import EngineResult, ImageToDrawingEngine
from imdraw.utils.io import LoadedImage, load_image, save_image

ProgressCallback = Callable[[str], None]


@dataclass(frozen=True)
class PipelineResult:
    input_path: str
    output_path: str | None
    selected_k: int
    timings: dict[str, float]
    original_size: tuple[int, int]
    working_size: tuple[int, int]


def process_loaded_image(
    loaded: LoadedImage,
    config: PipelineConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> EngineResult:
    cfg = config or balanced_defaults()
    engine = ImageToDrawingEngine(cfg)
    return engine.process_arrays(loaded.rgb, alpha=loaded.alpha, progress_callback=progress_callback)


def process_image_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    config: PipelineConfig | None = None,
    progress_callback: ProgressCallback | None = None,
) -> PipelineResult:
    cfg = config or balanced_defaults()
    loaded = load_image(input_path, preserve_alpha=cfg.preserve_alpha, apply_exif_orientation=True)
    result = process_loaded_image(loaded, cfg, progress_callback=progress_callback)

    output_path_str: str | None = None
    if output_path is not None:
        output_path = Path(output_path)
        save_image(output_path, result.rgb, alpha=result.alpha, metadata=loaded.metadata)
        output_path_str = str(output_path)

    return PipelineResult(
        input_path=str(input_path),
        output_path=output_path_str,
        selected_k=result.selected_k,
        timings=result.timings,
        original_size=result.original_size,
        working_size=result.working_size,
    )

