from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import streamlit as st

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from imdraw.interface.app import build_ui_config, process_for_ui
from imdraw.interface.components import (
    PRESETS,
    build_curtain_slider_html,
    center_crop_rgb,
    image_to_download_bytes,
)

def _inject_styles() -> None:
    css_path = Path(__file__).with_name("styles.css")
    css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

def _init_state() -> None:
    if "active_preset" not in st.session_state:
        _apply_preset("Balanced", rerun=False)
    st.session_state.setdefault("output_image", None)
    st.session_state.setdefault("uploaded_image", None)
    st.session_state.setdefault("status_text", "Ready")
    st.session_state.setdefault("selected_k", None)

def _apply_preset(name: str, rerun: bool = True) -> None:
    preset = PRESETS[name]
    st.session_state["active_preset"] = preset.name
    st.session_state["k"] = preset.k
    st.session_state["auto_k"] = preset.auto_k
    st.session_state["segments"] = preset.segments
    st.session_state["compactness"] = preset.compactness
    st.session_state["edge_strength"] = preset.edge_strength
    st.session_state["add_edges"] = preset.add_edges
    st.session_state["bilateral_sigma_color"] = preset.bilateral_sigma_color
    st.session_state["bilateral_sigma_spatial"] = preset.bilateral_sigma_spatial
    st.session_state["tv_weight"] = preset.tv_weight
    st.session_state["median_radius"] = preset.median_radius
    st.session_state["edge_sigma"] = preset.edge_sigma
    st.session_state["edge_mode"] = preset.edge_mode
    st.session_state.setdefault("kmin", 6)
    st.session_state.setdefault("kmax", 32)
    st.session_state.setdefault("kstep", 2)
    st.session_state.setdefault("slic_sigma", 0.0)
    st.session_state.setdefault("edge_dilation_radius", 1)
    st.session_state.setdefault("processing_scale", 1.0)
    st.session_state.setdefault("processing_max_side", 0)
    st.session_state.setdefault("seed", 0)
    if rerun:
        st.rerun()

def _numpy_from_upload(uploaded_file: Any) -> np.ndarray | None:
    if uploaded_file is None:
        return None
    img = Image.open(uploaded_file)
    if "A" in img.getbands():
        return np.array(img.convert("RGBA"), dtype=np.uint8)
    return np.array(img.convert("RGB"), dtype=np.uint8)

def _build_cfg_data_for_run() -> dict[str, Any]:
    return {
        "seed": int(st.session_state["seed"]),
        "k": int(st.session_state["k"]),
        "auto_k": bool(st.session_state["auto_k"]),
        "kmin": int(st.session_state["kmin"]),
        "kmax": int(st.session_state["kmax"]),
        "kstep": int(st.session_state["kstep"]),
        "segments": int(st.session_state["segments"]),
        "compactness": float(st.session_state["compactness"]),
        "slic_sigma": float(st.session_state["slic_sigma"]),
        "bilateral_sigma_color": float(st.session_state["bilateral_sigma_color"]),
        "bilateral_sigma_spatial": float(st.session_state["bilateral_sigma_spatial"]),
        "tv_weight": float(st.session_state["tv_weight"]),
        "median_radius": int(st.session_state["median_radius"]),
        "add_edges": bool(st.session_state["add_edges"]),
        "edge_mode": str(st.session_state["edge_mode"]),
        "edge_sigma": float(st.session_state["edge_sigma"]),
        "edge_strength": float(st.session_state["edge_strength"]),
        "edge_dilation_radius": int(st.session_state["edge_dilation_radius"]),
        "processing_scale": float(st.session_state["processing_scale"]),
        "processing_max_side": int(st.session_state["processing_max_side"]),
    }

def _run_generation(uploaded_image: np.ndarray) -> None:
    cfg_data = _build_cfg_data_for_run()
    cfg = build_ui_config(**cfg_data)

    progress = st.progress(0, text="Processing...")
    stage_to_progress = {
        "Smoothing...": 25,
        "Segmenting...": 55,
        "Painting...": 80,
        "Finalizing...": 100,
    }

    def _callback(stage: str) -> None:
        st.session_state["status_text"] = stage
        progress.progress(stage_to_progress.get(stage, 10), text=stage)

    rgb_input = uploaded_image[..., :3].astype(np.uint8)
    out, timings, selected_k = process_for_ui(rgb_input, cfg=cfg, progress_callback=_callback)
    st.session_state["output_image"] = out
    st.session_state["selected_k"] = selected_k
    st.session_state["status_text"] = "Ready"
    progress.empty()

def main() -> None:
    st.set_page_config(page_title="Image to Drawing", layout="wide")
    _inject_styles()
    _init_state()

    st.markdown('<div class="app-header"><h1>Image to Drawing</h1></div>', unsafe_allow_html=True)

    sidebar, main_content = st.columns([0.25, 0.75], gap="large")

    with sidebar:
        uploaded = st.file_uploader("Upload Image", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed")
        uploaded_image = _numpy_from_upload(uploaded)
        if uploaded_image is not None:
            if st.session_state.get("uploaded_image") is None or not np.array_equal(st.session_state["uploaded_image"], uploaded_image):
                st.session_state["uploaded_image"] = uploaded_image
                st.session_state["output_image"] = None # Reset output on new upload
        else:
            uploaded_image = st.session_state.get("uploaded_image")

        st.markdown("### Presets")
        preset_cols = st.columns(2)
        for idx, preset in enumerate(PRESETS.values()):
            with preset_cols[idx % 2]:
                is_active = st.session_state.get("active_preset") == preset.name
                if st.button(preset.name, key=f"preset_{preset.name}", use_container_width=True, type="primary" if is_active else "secondary"):
                    _apply_preset(preset.name)

        st.markdown("### Settings")
        tabs = st.tabs(["Basic", "Advanced"])
        with tabs[0]:
            st.slider("Palette Size (k)", min_value=2, max_value=64, key="k")
            st.slider("Detail Level", min_value=200, max_value=3000, step=50, key="segments")
            st.slider("Edge Definition", min_value=0.0, max_value=1.0, step=0.05, key="edge_strength")
            st.slider("Compactness", min_value=1.0, max_value=40.0, step=0.5, key="compactness")
            st.checkbox("Add Edges", key="add_edges")
        with tabs[1]:
            st.checkbox("Auto-k", key="auto_k")
            c1, c2 = st.columns(2)
            with c1:
                st.number_input("k min", min_value=2, max_value=128, step=1, key="kmin")
                st.number_input("k step", min_value=1, max_value=32, step=1, key="kstep")
            with c2:
                st.number_input("k max", min_value=2, max_value=128, step=1, key="kmax")
                st.number_input("Seed", key="seed")
            st.selectbox("Edge Mode", options=["canny", "sobel"], key="edge_mode")
            st.slider("Edge Sigma", min_value=0.0, max_value=4.0, step=0.1, key="edge_sigma")
            st.slider("SLIC Sigma", min_value=0.0, max_value=5.0, step=0.1, key="slic_sigma")
            st.slider("Bilat. Sigma Color", min_value=0.0, max_value=0.2, step=0.01, key="bilateral_sigma_color")
            st.slider("Bilat. Sigma Spatial", min_value=0.0, max_value=15.0, step=0.5, key="bilateral_sigma_spatial")
            st.slider("TV Denoise Weight", min_value=0.0, max_value=0.3, step=0.01, key="tv_weight")
            st.slider("Median Radius", min_value=0, max_value=4, step=1, key="median_radius")
            st.slider("Edge Dilation", min_value=0, max_value=4, step=1, key="edge_dilation_radius")
            st.slider("Scale", min_value=0.1, max_value=1.0, step=0.05, key="processing_scale")
            st.number_input("Max Side", min_value=0, max_value=12000, step=100, key="processing_max_side")

        if st.button("Generate", use_container_width=True, type="primary"):
            if uploaded_image is None:
                st.warning("Please upload an image first.")
            else:
                _run_generation(uploaded_image)

    with main_content:
        output = st.session_state.get("output_image")
        if uploaded_image is None:
            st.markdown(
                '<div class="placeholder-box">Upload an image to begin</div>',
                unsafe_allow_html=True
            )
        elif output is None:
            st.image(uploaded_image[..., :3], use_container_width=True)
        else:
            before_rgb = uploaded_image[..., :3]
            
            # Adjust columns so View Mode fits nicely
            view_col1, view_col2 = st.columns([0.4, 0.6])
            with view_col2:
                compare_mode = st.radio("View Mode", ["Curtain", "Side-by-Side", "Result Only"], horizontal=True, label_visibility="collapsed")
            
            if compare_mode == "Curtain":
                html_str = build_curtain_slider_html(before_rgb, output, height_px=650)
                st.components.v1.html(html_str, height=720, scrolling=False)
            elif compare_mode == "Side-by-Side":
                c1, c2 = st.columns(2)
                with c1:
                    st.image(before_rgb, caption="Original", use_container_width=True)
                with c2:
                    st.image(output, caption="Generated", use_container_width=True)
            else:
                st.image(output, use_container_width=True)

            d1, d2 = st.columns(2)
            png_data = image_to_download_bytes(output, "PNG")
            jpg_data = image_to_download_bytes(output, "JPEG")
            with d1:
                st.download_button("Download PNG", data=png_data, file_name="imdraw_output.png", mime="image/png", use_container_width=True)
            with d2:
                st.download_button("Download JPG", data=jpg_data, file_name="imdraw_output.jpg", mime="image/jpeg", use_container_width=True)

if __name__ == "__main__":
    main()
