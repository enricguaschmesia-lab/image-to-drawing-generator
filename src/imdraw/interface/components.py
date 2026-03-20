from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image

def format_timing_summary(timings: dict[str, float]) -> str:
    ordered = ["smoothing", "segmenting", "painting", "finalizing"]
    parts = [f"{k}: {timings[k]:.2f}s" for k in ordered if k in timings]
    return " | ".join(parts)


@dataclass(frozen=True)
class Preset:
    name: str
    description: str
    k: int
    auto_k: bool
    segments: int
    compactness: float
    edge_strength: float
    add_edges: bool
    bilateral_sigma_color: float
    bilateral_sigma_spatial: float
    tv_weight: float
    median_radius: int
    edge_sigma: float
    edge_mode: str


PRESETS: dict[str, Preset] = {
    "Balanced": Preset(
        name="Balanced",
        description="Conservative, general-purpose painterly output.",
        k=18,
        auto_k=False,
        segments=1500,
        compactness=8.0,
        edge_strength=0.45,
        add_edges=True,
        bilateral_sigma_color=0.08,
        bilateral_sigma_spatial=3.0,
        tv_weight=0.0,
        median_radius=1,
        edge_sigma=1.0,
        edge_mode="canny",
    ),
    "Soft": Preset(
        name="Soft",
        description="More smoothing and softer contours.",
        k=20,
        auto_k=False,
        segments=1200,
        compactness=7.0,
        edge_strength=0.25,
        add_edges=True,
        bilateral_sigma_color=0.10,
        bilateral_sigma_spatial=4.0,
        tv_weight=0.05,
        median_radius=2,
        edge_sigma=1.6,
        edge_mode="canny",
    ),
    "Bold": Preset(
        name="Bold",
        description="Stronger abstraction and edge definition.",
        k=12,
        auto_k=False,
        segments=900,
        compactness=10.0,
        edge_strength=0.75,
        add_edges=True,
        bilateral_sigma_color=0.07,
        bilateral_sigma_spatial=2.5,
        tv_weight=0.02,
        median_radius=1,
        edge_sigma=0.9,
        edge_mode="canny",
    ),
    "Sketch": Preset(
        name="Sketch",
        description="Directional line emphasis with restrained color flattening.",
        k=14,
        auto_k=False,
        segments=1300,
        compactness=9.0,
        edge_strength=0.80,
        add_edges=True,
        bilateral_sigma_color=0.06,
        bilateral_sigma_spatial=2.0,
        tv_weight=0.01,
        median_radius=0,
        edge_sigma=1.0,
        edge_mode="sobel",
    ),
}


def center_crop_rgb(image: np.ndarray, size: int = 256) -> np.ndarray:
    h, w = image.shape[:2]
    if h == 0 or w == 0:
        return image
    crop = min(size, h, w)
    y0 = (h - crop) // 2
    x0 = (w - crop) // 2
    return image[y0 : y0 + crop, x0 : x0 + crop]


def image_to_png_base64(image: np.ndarray) -> str:
    pil = Image.fromarray(image.astype(np.uint8))
    buffer = BytesIO()
    pil.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def image_to_download_bytes(image: np.ndarray, fmt: str) -> bytes:
    pil = Image.fromarray(image.astype(np.uint8))
    buf = BytesIO()
    if fmt.upper() == "JPEG":
        pil = pil.convert("RGB")
    pil.save(buf, format=fmt.upper())
    return buf.getvalue()


def build_curtain_slider_html(before: np.ndarray, after: np.ndarray, height_px: int = 520) -> str:
    before_b64 = image_to_png_base64(before)
    after_b64 = image_to_png_base64(after)
    return f"""
<style>
  .cmp-shell {{
    width: 100%;
    height: 100%;
    display: flex;
    flex-direction: column;
  }}
  .cmp-wrap {{
    position: relative;
    width: 100%;
    height: {height_px}px;
    border: none;
    overflow: hidden;
    background-color: transparent;
  }}
  .cmp-wrap img {{
    position: absolute;
    top: 0; left: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    user-select: none;
    pointer-events: none;
  }}
  .cmp-after {{
    clip-path: inset(0 0 0 50%);
  }}
  .cmp-divider {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 2px;
    background-color: #5c67ff;
    box-shadow: 0 0 4px rgba(0,0,0,0.5);
    z-index: 10;
    transform: translateX(-50%);
  }}
  .cmp-divider::after {{
    content: '';
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 32px;
    height: 32px;
    background-color: #5c67ff;
    border-radius: 50%;
    border: 2px solid #fff;
    box-shadow: 0 2px 6px rgba(0,0,0,0.3);
  }}
  .cmp-range {{
    position: absolute;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    margin: 0;
    opacity: 0;
    cursor: ew-resize;
    z-index: 20;
  }}
</style>
<div class="cmp-shell">
  <div class="cmp-wrap" id="cmp-wrap">
    <img src="data:image/png;base64,{before_b64}" alt="Before image"/>
    <img src="data:image/png;base64,{after_b64}" class="cmp-after" id="cmp-after" alt="After image"/>
    <div class="cmp-divider" id="cmp-divider"></div>
    <input class="cmp-range" id="cmp-range" type="range" min="0" max="100" value="50" aria-label="Curtain comparison slider" />
  </div>
</div>
<script>
  const range = document.getElementById("cmp-range");
  const after = document.getElementById("cmp-after");
  const divider = document.getElementById("cmp-divider");
  function updateCmp(v) {{
    after.style.clipPath = `inset(0 0 0 ${{v}}%)`;
    divider.style.left = `${{v}}%`;
  }}
  range.addEventListener("input", (e) => updateCmp(e.target.value));
  updateCmp(50);
</script>
"""
