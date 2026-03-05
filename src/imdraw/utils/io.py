from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageOps


ResampleMethod = Literal["nearest", "bilinear", "bicubic", "lanczos"]

_RESAMPLE_MAP: dict[ResampleMethod, int] = {
    "nearest": Image.Resampling.NEAREST,
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
}


@dataclass(frozen=True)
class ImageMetadata:
    """Serializable metadata that we can safely round-trip when saving."""

    source_path: str
    format: str | None
    original_mode: str
    width: int
    height: int
    exif: bytes | None
    icc_profile: bytes | None
    dpi: tuple[int, int] | None


@dataclass(frozen=True)
class LoadedImage:
    """Image payload with normalized RGB and optional alpha channel."""

    rgb: np.ndarray
    alpha: np.ndarray | None
    metadata: ImageMetadata


def _to_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """Convert image array to contiguous uint8 RGB."""
    if arr.dtype == np.uint8:
        out = arr
    else:
        out = np.clip(arr, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(out)


def _extract_metadata(img: Image.Image, source_path: Path) -> ImageMetadata:
    dpi = img.info.get("dpi")
    dpi_tuple: tuple[int, int] | None = None
    if isinstance(dpi, tuple) and len(dpi) == 2:
        dpi_tuple = (int(dpi[0]), int(dpi[1]))

    return ImageMetadata(
        source_path=str(source_path),
        format=img.format,
        original_mode=img.mode,
        width=img.width,
        height=img.height,
        exif=img.info.get("exif"),
        icc_profile=img.info.get("icc_profile"),
        dpi=dpi_tuple,
    )


def load_image(path: str | Path, preserve_alpha: bool = True, apply_exif_orientation: bool = True) -> LoadedImage:
    """
    Load image from disk and normalize pixels to RGB(+A) uint8 arrays.

    - `rgb` is always HxWx3 uint8.
    - `alpha` is either HxW uint8 or None.
    - EXIF orientation can be applied deterministically at load time.
    """
    src = Path(path)
    with Image.open(src) as img:
        metadata = _extract_metadata(img, src)

        if apply_exif_orientation:
            img = ImageOps.exif_transpose(img)

        if preserve_alpha and "A" in img.getbands():
            rgba = img.convert("RGBA")
            arr = np.array(rgba, dtype=np.uint8)
            rgb = _to_uint8_rgb(arr[..., :3])
            alpha = np.ascontiguousarray(arr[..., 3])
        else:
            rgb = _to_uint8_rgb(np.array(img.convert("RGB"), dtype=np.uint8))
            alpha = None

    return LoadedImage(rgb=rgb, alpha=alpha, metadata=metadata)


def deterministic_resize(image: np.ndarray, size: tuple[int, int], method: ResampleMethod = "bicubic") -> np.ndarray:
    """
    Deterministic resize for numpy image arrays.

    `size` format is (width, height) to match PIL.
    Supports HxW, HxWx3, HxWx4 arrays.
    """
    if method not in _RESAMPLE_MAP:
        raise ValueError(f"Unsupported resample method: {method}")

    if image.ndim not in (2, 3):
        raise ValueError(f"Expected 2D/3D image array, got ndim={image.ndim}")

    pil_image = Image.fromarray(_to_uint8_rgb(image) if image.ndim == 3 else np.ascontiguousarray(image))
    resized = pil_image.resize(size, _RESAMPLE_MAP[method])
    return np.ascontiguousarray(np.array(resized, dtype=np.uint8))


def save_image(
    path: str | Path,
    rgb: np.ndarray,
    alpha: np.ndarray | None = None,
    metadata: ImageMetadata | None = None,
    format_hint: str | None = None,
) -> None:
    """
    Save RGB or RGBA image preserving safe metadata fields (EXIF/ICC/DPI).
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rgb_u8 = _to_uint8_rgb(rgb)
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise ValueError("Expected RGB array shaped HxWx3")

    mode = "RGB"
    payload = rgb_u8
    if alpha is not None:
        alpha_u8 = np.ascontiguousarray(np.clip(alpha, 0, 255).astype(np.uint8))
        if alpha_u8.shape != rgb_u8.shape[:2]:
            raise ValueError("Alpha channel shape must match RGB height/width")
        payload = np.dstack([rgb_u8, alpha_u8])
        mode = "RGBA"

    img = Image.fromarray(payload, mode=mode)

    save_kwargs: dict[str, Any] = {}
    if metadata is not None:
        if metadata.icc_profile:
            save_kwargs["icc_profile"] = metadata.icc_profile
        if metadata.exif:
            save_kwargs["exif"] = metadata.exif
        if metadata.dpi:
            save_kwargs["dpi"] = metadata.dpi

    fmt_src = format_hint or out_path.suffix.lstrip(".") or (metadata.format if metadata else None) or "PNG"
    fmt = fmt_src.upper()

    # JPEG does not support alpha.
    if fmt in {"JPG", "JPEG"} and mode == "RGBA":
        img = img.convert("RGB")

    img.save(out_path, format=fmt, **save_kwargs)
