#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Painterly quantization with auto-k selection (superpixel-based "paint" style).

Usage:
    python paintify.py INPUT.jpg OUTPUT.png [--k 0] [--segments 1500] [--compactness 18]
                                           [--bilat_color 0.08] [--bilat_spatial 3.0]
                                           [--median_radius 1]
                                           [--no_edges] [--edge_sigma 1.0] [--edge_strength 0.9]
                                           [--kmin 4] [--kmax 24] [--kstep 2]

If --k <= 0, the script selects k automatically on a preview by maximizing:
    Score(k) = -BIC(inertia) + w_edge * edge_preserve + w_flat * flatness
and then runs the full-resolution pipeline with the selected k.
"""

import argparse
import math
import time
import numpy as np
from PIL import Image

from sklearn.cluster import MiniBatchKMeans

from skimage.color import rgb2lab, lab2rgb, rgb2gray
from skimage.restoration import denoise_bilateral
from skimage.segmentation import slic
from skimage.filters import sobel
from skimage.feature import canny
from skimage.morphology import dilation, disk
from skimage.filters.rank import median as rank_median
from skimage.util import img_as_ubyte, img_as_float32
from skimage.transform import resize
from skimage.filters.rank import median as rank_median
from skimage.morphology import disk
import numpy as np


# -----------------------
# I/O
# -----------------------

def _load_rgb_uint8(path):
    img = Image.open(path).convert("RGB")
    return np.array(img, dtype=np.uint8)

def _save_rgb_uint8(path, arr):
    Image.fromarray(arr, mode="RGB").save(path)


# -----------------------
# Small utilities
# -----------------------

def _rank_median_compat(channel_u8, radius):
    """rank.median with new (footprint=) and old (selem=) API support."""
    fp = disk(radius)
    # Ensure uint8 as required by rank filters
    ch = channel_u8.astype(np.uint8, copy=False)
    try:
        # Newer scikit-image
        return rank_median(ch, footprint=fp)
    except TypeError:
        # Older scikit-image
        return rank_median(ch, selem=fp)

def _median_per_channel(rgb_uint8, radius=1):
    if radius <= 0:
        return rgb_uint8
    out = np.empty_like(rgb_uint8)
    out[..., 0] = _rank_median_compat(rgb_uint8[..., 0], radius)
    out[..., 1] = _rank_median_compat(rgb_uint8[..., 1], radius)
    out[..., 2] = _rank_median_compat(rgb_uint8[..., 2], radius)
    return out

def _overlay_edges(rgb_uint8, edges_bool, strength=0.9):
    out = rgb_uint8.astype(np.float32) / 255.0
    mask = edges_bool.astype(np.float32)
    dark = (1.0 - strength)
    out = out * (1.0 - mask[..., None] * (1.0 - dark))
    return (out * 255.0).clip(0, 255).astype(np.uint8)

def _bic_from_inertia(inertia, n_samples, k, d):
    # Spherical Gaussian proxy: inertia = sum of squared residuals
    sigma2 = max(inertia / (n_samples * d), 1e-12)
    ll = -0.5 * n_samples * d * (math.log(2 * math.pi * sigma2) + 1.0)  # up to constants
    p = k * d + 1  # k*d centroid params + 1 variance
    return -2.0 * ll + p * math.log(n_samples)

def _edge_flatness_score(src_rgb_f, q_rgb_uint8):
    src_gray = rgb2gray(src_rgb_f)
    sob_src = sobel(src_gray)
    thr = np.percentile(sob_src, 80.0)  # focus on strong contours
    edge_mask = sob_src > thr

    q_gray = rgb2gray(q_rgb_uint8.astype(np.float32) / 255.0)
    sob_q = sobel(q_gray)

    if edge_mask.any():
        edge_preserve = float(sob_q[edge_mask].mean())
    else:
        edge_preserve = float(sob_q.mean())

    flatness = 1.0 / (float(sob_q.mean()) + 1e-6)
    return edge_preserve, flatness


# -----------------------
# Core painterly pipeline (superpixel → palette over segments)
# -----------------------

def _paint_pipeline(
    rgb_uint8,
    k,
    n_segments=1500,
    compactness=18.0,
    add_edges=True,
    edge_sigma=1.0,
    edge_strength=0.9,
    median_radius=1,
    bilateral_sigma_color=0.08,
    bilateral_sigma_spatial=3.0,
):
    print(f"[Paint Pipeline] Starting with k={k}, segments={n_segments}")
    
    # 1) Pre-smoothing to suppress tiny textures
    print("[Paint Pipeline] Step 1: Pre-smoothing with bilateral filtering...")
    step_start = time.time()
    rgb_f = img_as_float32(rgb_uint8)
    smooth = denoise_bilateral(
        rgb_f,
        sigma_color=bilateral_sigma_color,
        sigma_spatial=bilateral_sigma_spatial,
        channel_axis=-1,
    )
    step_time = time.time() - step_start
    print(f"[Paint Pipeline] Step 1 completed in {step_time:.2f} seconds")

    # 2) Superpixels on smoothed image
    print(f"[Paint Pipeline] Step 2: Creating {n_segments} superpixels with SLIC...")
    step_start = time.time()
    # note: slic returns labels [0..S-1]
    labels = slic(
        (smooth * 1.0).clip(0, 1),
        n_segments=int(n_segments),
        compactness=float(compactness),
        start_label=0,
        channel_axis=-1,
        convert2lab=True,  # faster convergence
        enforce_connectivity=True,
    )
    H, W = labels.shape
    S = labels.max() + 1
    step_time = time.time() - step_start
    print(f"[Paint Pipeline] Step 2 completed in {step_time:.2f} seconds (created {S} segments)")

    # 3) Mean Lab color per segment
    print("[Paint Pipeline] Step 3: Computing mean Lab color per segment...")
    step_start = time.time()
    lab = rgb2lab(smooth)
    sums = np.zeros((S, 3), dtype=np.float64)
    counts = np.bincount(labels.ravel(), minlength=S).astype(np.float64)
    for c in range(3):
        sums[:, c] = np.bincount(labels.ravel(), weights=lab[..., c].ravel(), minlength=S)
    seg_lab = (sums / counts[:, None]).astype(np.float32)  # (S,3)
    step_time = time.time() - step_start
    print(f"[Paint Pipeline] Step 3 completed in {step_time:.2f} seconds")

    # 4) K-means on segment mean Lab (palette learning)
    print(f"[Paint Pipeline] Step 4: Learning {k}-color palette with K-means...")
    step_start = time.time()
    kmeans = MiniBatchKMeans(
        n_clusters=int(k),
        init="k-means++",
        batch_size=2048,
        max_iter=200,
        n_init="auto",
        random_state=0,
    )
    seg_ids = kmeans.fit_predict(seg_lab)            # (S,)
    centers = kmeans.cluster_centers_.astype(np.float32)  # (k,3)
    step_time = time.time() - step_start
    print(f"[Paint Pipeline] Step 4 completed in {step_time:.2f} seconds")

    # 5) Map each segment to its palette color and reconstruct
    print("[Paint Pipeline] Step 5: Reconstructing image with palette colors...")
    step_start = time.time()
    lab_q = centers[seg_ids][labels]  # (H,W,3)
    rgb_q = (lab2rgb(lab_q) * 255.0).clip(0, 255).astype(np.uint8)
    step_time = time.time() - step_start
    print(f"[Paint Pipeline] Step 5 completed in {step_time:.2f} seconds")

    # 6) Optional median to soften small jaggies
    if median_radius > 0:
        print(f"[Paint Pipeline] Step 6: Applying median filter (radius={median_radius})...")
        step_start = time.time()
        rgb_q = _median_per_channel(rgb_q, radius=median_radius)
        step_time = time.time() - step_start
        print(f"[Paint Pipeline] Step 6 completed in {step_time:.2f} seconds")
    else:
        print("[Paint Pipeline] Step 6: Skipping median filter (radius=0)")

    # 7) Optional edge overlay
    if add_edges:
        print(f"[Paint Pipeline] Step 7: Adding edge overlay (sigma={edge_sigma}, strength={edge_strength})...")
        step_start = time.time()
        gray = rgb2gray(smooth)
        edges = canny(gray, sigma=edge_sigma)
        edges = dilation(edges)
        rgb_q = _overlay_edges(rgb_q, edges, strength=edge_strength)
        step_time = time.time() - step_start
        print(f"[Paint Pipeline] Step 7 completed in {step_time:.2f} seconds")
    else:
        print("[Paint Pipeline] Step 7: Skipping edge overlay")

    print("[Paint Pipeline] Paint pipeline completed!")
    return rgb_q


# -----------------------
# Auto-k via preview scoring (paint mode)
# -----------------------

def _quantize_preview_paint(
    rgb_small_uint8,
    k,
    n_segments,
    compactness,
    bilateral_sigma_color,
    bilateral_sigma_spatial,
    median_radius,
    add_edges,
    edge_sigma,
    edge_strength,
):
    """
    Run a fast paint-like pass on a small image, compute:
    - palette k-means inertia over segment means (for BIC)
    - preview image for edge/flatness scoring
    Returns (preview_rgb_uint8, inertia, n_samples_for_bic)
    """
    # Pre-smoothing
    rgb_f = img_as_float32(rgb_small_uint8)
    smooth = denoise_bilateral(
        rgb_f,
        sigma_color=bilateral_sigma_color,
        sigma_spatial=bilateral_sigma_spatial,
        channel_axis=-1,
    )

    # SLIC
    labels = slic(
        (smooth * 1.0).clip(0, 1),
        n_segments=int(n_segments),
        compactness=float(compactness),
        start_label=0,
        channel_axis=-1,
        convert2lab=True,
        enforce_connectivity=True,
    )
    H, W = labels.shape
    S = labels.max() + 1

    # Segment Lab means
    lab = rgb2lab(smooth)
    sums = np.zeros((S, 3), dtype=np.float64)
    counts = np.bincount(labels.ravel(), minlength=S).astype(np.float64)
    for c in range(3):
        sums[:, c] = np.bincount(labels.ravel(), weights=lab[..., c].ravel(), minlength=S)
    seg_lab = (sums / counts[:, None]).astype(np.float32)  # (S,3)

    # K-means on segment means
    kmeans = MiniBatchKMeans(
        n_clusters=int(k),
        init="k-means++",
        batch_size=2048,
        max_iter=150,
        n_init="auto",
        random_state=0,
    )
    seg_ids = kmeans.fit_predict(seg_lab)
    centers = kmeans.cluster_centers_.astype(np.float32)
    inertia = float(kmeans.inertia_)   # sum of squared distances in Lab space (over S samples)

    # Reconstruct preview
    lab_q = centers[seg_ids][labels]
    rgb_q = (lab2rgb(lab_q) * 255.0).clip(0, 255).astype(np.uint8)

    if median_radius > 0:
        rgb_q = _median_per_channel(rgb_q, radius=median_radius)
    if add_edges:
        gray = rgb2gray(smooth)
        edges = canny(gray, sigma=edge_sigma)
        edges = dilation(edges)
        rgb_q = _overlay_edges(rgb_q, edges, strength=edge_strength)

    return rgb_q, inertia, S  # use S (segments) as n_samples for BIC on this model


def _auto_k_for_paint(
    rgb_uint8,
    kmin=4,
    kmax=24,
    kstep=2,
    n_segments=1500,
    compactness=18.0,
    bilateral_sigma_color=0.08,
    bilateral_sigma_spatial=3.0,
    median_radius=1,
    add_edges=True,
    edge_sigma=1.0,
    edge_strength=0.9,
):
    print(f"[Auto-K] Starting automatic k selection (range: {kmin}-{kmax}, step: {kstep})")
    auto_start = time.time()
    
    # Downsample longest side to ~900 px for a balanced speed/accuracy
    print("[Auto-K] Preparing preview image...")
    H, W = rgb_uint8.shape[:2]
    scale = 900.0 / max(H, W)
    if scale < 1.0:
        small = resize(
            rgb_uint8,
            (max(1, int(round(H * scale))), max(1, int(round(W * scale)))),
            preserve_range=True, anti_aliasing=True
        ).astype(np.uint8)
    else:
        small = rgb_uint8

    # Keep SLIC density similar across scales (segments scale ~ area)
    area_scale = (small.shape[0] * small.shape[1]) / float(H * W)
    n_segments_small = max(200, int(round(n_segments * area_scale)))
    print(f"[Auto-K] Preview size: {small.shape[0]}x{small.shape[1]} with {n_segments_small} segments")

    src_small_f = img_as_float32(small)

    best_k, best_score = None, -1e19
    w_edge = 1.0
    w_flat = 0.5
    
    num_tests = len(range(int(kmin), int(kmax) + 1, int(kstep)))
    test_count = 0

    for k in range(int(kmin), int(kmax) + 1, int(kstep)):
        test_count += 1
        print(f"[Auto-K] Testing k={k} ({test_count}/{num_tests})...")
        k_start = time.time()
        
        preview, inertia, n_samps = _quantize_preview_paint(
            small, k, n_segments_small, compactness,
            bilateral_sigma_color, bilateral_sigma_spatial,
            median_radius, add_edges, edge_sigma, edge_strength
        )
        d = 3  # Lab dims
        bic = _bic_from_inertia(inertia, n_samps, k, d)
        edge_preserve, flatness = _edge_flatness_score(src_small_f, preview)
        score = (-bic) + w_edge * edge_preserve + w_flat * flatness
        
        k_time = time.time() - k_start
        print(f"[Auto-K] k={k} scored {score:.3f} in {k_time:.2f}s", end="")
        
        if score > best_score:
            best_score, best_k = score, k
            print(" ← NEW BEST")
        else:
            print()

    auto_time = time.time() - auto_start
    print(f"[Auto-K] Selected k={best_k} (score: {best_score:.3f}) in {auto_time:.2f} seconds")
    return best_k


# -----------------------
# CLI
# -----------------------

def _build_argparser():
    ap = argparse.ArgumentParser(description="Painterly image via superpixels with auto-k selection.")
    ap.add_argument("input", type=str, help="Input image path")
    ap.add_argument("output", type=str, help="Output image path (PNG/JPG)")
    ap.add_argument("--k", type=int, default=0, help="Palette size; <=0 enables auto-k selection")

    ap.add_argument("--segments", type=int, default=1500, help="Target number of SLIC superpixels")
    ap.add_argument("--compactness", type=float, default=8.0, help="SLIC compactness (higher → more regular shapes)")

    ap.add_argument("--bilat_color", type=float, default=0.08, help="Bilateral sigma_color (pre-smoothing)")
    ap.add_argument("--bilat_spatial", type=float, default=3.0, help="Bilateral sigma_spatial (pre-smoothing)")

    ap.add_argument("--median_radius", type=int, default=1, help="Radius for rank median per channel (post)")

    ap.add_argument("--no_edges", action="store_true", help="Disable edge overlay")
    ap.add_argument("--edge_sigma", type=float, default=1.0, help="Canny sigma for edge overlay")
    ap.add_argument("--edge_strength", type=float, default=0.9, help="Edge darkening strength (0..1)")

    ap.add_argument("--kmin", type=int, default=80, help="Auto-k search: minimum k")
    ap.add_argument("--kmax", type=int, default=100, help="Auto-k search: maximum k")
    ap.add_argument("--kstep", type=int, default=5, help="Auto-k search: step")

    return ap


def main():
    ap = _build_argparser()
    args = ap.parse_args()

    print(f"[Main] Loading image: {args.input}")
    main_start = time.time()
    rgb = _load_rgb_uint8(args.input)
    print(f"[Main] Loaded image with dimensions: {rgb.shape[0]}x{rgb.shape[1]}x{rgb.shape[2]}")

    # Decide k
    decide_k = args.k
    if decide_k <= 0:
        decide_k = _auto_k_for_paint(
            rgb_uint8=rgb,
            kmin=args.kmin,
            kmax=args.kmax,
            kstep=args.kstep,
            n_segments=args.segments,
            compactness=args.compactness,
            bilateral_sigma_color=args.bilat_color,
            bilateral_sigma_spatial=args.bilat_spatial,
            median_radius=args.median_radius,
            add_edges=not args.no_edges,
            edge_sigma=args.edge_sigma,
            edge_strength=args.edge_strength,
        )
    else:
        print(f"[Main] Using manual k = {decide_k}")

    # Full-resolution paint pipeline
    print(f"[Main] Starting full-resolution processing...")
    pipeline_start = time.time()
    out = _paint_pipeline(
        rgb_uint8=rgb,
        k=decide_k,
        n_segments=args.segments,
        compactness=args.compactness,
        add_edges=not args.no_edges,
        edge_sigma=args.edge_sigma,
        edge_strength=args.edge_strength,
        median_radius=args.median_radius,
        bilateral_sigma_color=args.bilat_color,
        bilateral_sigma_spatial=args.bilat_spatial,
    )
    pipeline_time = time.time() - pipeline_start

    print(f"[Main] Saving result to: {args.output}")
    save_start = time.time()
    _save_rgb_uint8(args.output, out)
    save_time = time.time() - save_start
    
    total_time = time.time() - main_start
    print(f"[Main] Image saved in {save_time:.2f} seconds")
    print(f"[Main] Total processing time: {total_time:.2f} seconds")


if __name__ == "__main__":
    main()
