from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

EdgeMode = Literal["canny", "sobel"]


@dataclass(frozen=True)
class ResizeConfig:
    processing_scale: float = 1.0
    processing_max_side: int | None = None
    upscale_back_to_original: bool = True
    resample_method: Literal["nearest", "bilinear", "bicubic", "lanczos"] = "bicubic"

    def validate(self) -> None:
        if self.processing_scale <= 0:
            raise ValueError("processing_scale must be > 0")
        if self.processing_max_side is not None and self.processing_max_side <= 0:
            raise ValueError("processing_max_side must be > 0 when provided")


@dataclass(frozen=True)
class PreprocessConfig:
    bilateral_sigma_color: float = 0.08
    bilateral_sigma_spatial: float = 3.0
    tv_weight: float = 0.0

    def validate(self) -> None:
        if self.bilateral_sigma_color < 0:
            raise ValueError("bilateral_sigma_color must be >= 0")
        if self.bilateral_sigma_spatial < 0:
            raise ValueError("bilateral_sigma_spatial must be >= 0")
        if self.tv_weight < 0:
            raise ValueError("tv_weight must be >= 0")


@dataclass(frozen=True)
class SegmentationConfig:
    n_segments: int = 1500
    compactness: float = 8.0
    slic_sigma: float = 0.0
    enforce_connectivity: bool = True

    def validate(self) -> None:
        if self.n_segments <= 0:
            raise ValueError("n_segments must be > 0")
        if self.compactness < 0:
            raise ValueError("compactness must be >= 0")
        if self.slic_sigma < 0:
            raise ValueError("slic_sigma must be >= 0")


@dataclass(frozen=True)
class PaletteConfig:
    k: int = 18
    auto_k: bool = False
    kmin: int = 4
    kmax: int = 24
    kstep: int = 2
    batch_size: int = 4096
    max_iter: int = 200
    n_init: int | str = "auto"

    def validate(self) -> None:
        if self.k == 0 and not self.auto_k:
            raise ValueError("k=0 requires auto_k=True")
        if self.k < 0:
            raise ValueError("k must be >= 0")
        if self.kmin <= 1:
            raise ValueError("kmin must be > 1")
        if self.kmax < self.kmin:
            raise ValueError("kmax must be >= kmin")
        if self.kstep <= 0:
            raise ValueError("kstep must be > 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be > 0")


@dataclass(frozen=True)
class StylizeConfig:
    median_radius: int = 1
    add_edges: bool = True
    edge_mode: EdgeMode = "canny"
    edge_sigma: float = 1.0
    edge_strength: float = 0.9
    edge_dilation_radius: int = 1
    sobel_percentile: float = 75.0

    def validate(self) -> None:
        if self.median_radius < 0:
            raise ValueError("median_radius must be >= 0")
        if self.edge_sigma < 0:
            raise ValueError("edge_sigma must be >= 0")
        if not 0.0 <= self.edge_strength <= 1.0:
            raise ValueError("edge_strength must be in [0, 1]")
        if self.edge_dilation_radius < 0:
            raise ValueError("edge_dilation_radius must be >= 0")
        if not 0 <= self.sobel_percentile <= 100:
            raise ValueError("sobel_percentile must be in [0, 100]")


@dataclass(frozen=True)
class PipelineConfig:
    seed: int = 0
    preserve_alpha: bool = True
    resize: ResizeConfig = field(default_factory=ResizeConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)
    palette: PaletteConfig = field(default_factory=PaletteConfig)
    stylize: StylizeConfig = field(default_factory=StylizeConfig)

    def validate(self) -> None:
        self.resize.validate()
        self.preprocess.validate()
        self.segmentation.validate()
        self.palette.validate()
        self.stylize.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def balanced_defaults(seed: int = 0) -> PipelineConfig:
    return PipelineConfig(seed=seed)

