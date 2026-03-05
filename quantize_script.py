# quantize_painterly.py
# Run with: python quantize_painterly.py
# Processes all images in current folder into painterly 10-color versions.

import os
import sys
import glob
import numpy as np
from PIL import Image

from sklearn.cluster import MiniBatchKMeans

from skimage.color import rgb2lab, lab2rgb, rgb2gray
from skimage.restoration import denoise_bilateral, denoise_tv_chambolle
from skimage.segmentation import slic
from skimage.feature import canny
from skimage.filters import sobel
from skimage.morphology import dilation, disk
from skimage.filters.rank import median as rank_median
from skimage.util import img_as_ubyte, img_as_float32

# =======================
# ======  CONFIG  =======
# =======================
# Global style (we use painterly superpixels as requested)
STYLE = "paint"           # options: "paint" (superpixel painterly) or "poster" (bilateral+KMeans)

# Palette size
K_COLORS = 30

# --- Superpixel (paint) controls ---
SEGMENTS = 1600            # fewer => larger strokes; more => finer detail
COMPACTNESS = 9.0        # higher => more spatially regular, less edge hugging
SLIC_SIGMA = 1.0          # Gaussian blur inside SLIC to suppress fine edges (0 disables)

# --- Preprocessing to suppress small details ---
DOWNSCALE = 0.95         # process at smaller size, then upscale back; 1.0 disables
TV_WEIGHT = 0.15          # total variation denoise to wipe textures; 0 disables

# --- Edge overlay (set NO_EDGES=True to disable completely) ---
NO_EDGES = False
EDGE_SIGMA = 2.2          # higher => ignore small edges
EDGE_STRENGTH = 0.45      # 0..1 multiplicative darkening along edges

# --- Poster mode (if you switch STYLE="poster") ---
BILAT_SIGMA_COLOR = 0.12  # 0.04..0.15 typical
BILAT_SIGMA_SPATIAL = 8.0 # pixels
POST_MEDIAN_RADIUS = 2    # flatten tiny specks; 0 disables

# File discovery
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
OUTPUT_SUFFIX = "_paint" if STYLE == "paint" else "_poster"
OUTPUT_FORMAT = "PNG"     # "PNG" recommended (lossless)

# Random seed (for reproducibility of KMeans)
RANDOM_STATE = 0
# =======================


def _overlay_edges(rgb_uint8, edge_mask, strength=1.0):
    """Darken along edges; strength in [0,1]."""
    out = rgb_uint8.copy().astype(np.float32)
    darken = (1.0 - 0.7 * strength)
    out[edge_mask] *= darken
    return out.clip(0, 255).astype(np.uint8)


def _median_per_channel(rgb_uint8, radius=1):
    """Fast denoise inside flat regions; works on uint8. Handles skimage API changes."""
    if radius <= 0:
        return rgb_uint8
    se = disk(radius)
    out = np.empty_like(rgb_uint8)
    for c in range(3):
        try:
            # skimage >= 0.20
            out[..., c] = rank_median(rgb_uint8[..., c], footprint=se)
        except TypeError:
            # skimage < 0.20
            out[..., c] = rank_median(rgb_uint8[..., c], selem=se)
    return out


def painterly_poster(rgb, k=10, bilateral_sigma_color=0.08, bilateral_sigma_spatial=3,
                     post_median_radius=1, add_edges=True, edge_sigma=1.0, edge_strength=0.9):
    """Edge-preserving smoothing -> KMeans palette -> optional edges."""
    rgb_f = img_as_float32(rgb)
    smooth = denoise_bilateral(
        rgb_f, sigma_color=bilateral_sigma_color, sigma_spatial=bilateral_sigma_spatial, channel_axis=-1
    )

    lab = rgb2lab(smooth)
    H, W, _ = lab.shape
    X = lab.reshape(-1, 3).astype(np.float32)

    kmeans = MiniBatchKMeans(
        n_clusters=k, init="k-means++", batch_size=4096, max_iter=100, n_init="auto", random_state=RANDOM_STATE
    )
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_

    lab_q = centers[labels].reshape(H, W, 3)
    rgb_q = (lab2rgb(lab_q) * 255.0).clip(0, 255).astype(np.uint8)

    if post_median_radius > 0:
        rgb_q = _median_per_channel(rgb_q, radius=post_median_radius)

    if add_edges:
        gray = rgb2gray(smooth)
        edges = canny(gray, sigma=edge_sigma)
        edges = dilation(edges)
        rgb_q = _overlay_edges(rgb_q, edges, strength=edge_strength)

    return rgb_q


def painterly_superpixels(rgb, k=10, n_segments=1200, compactness=12.0, slic_sigma=0.0,
                          add_edges=True, edge_sigma=1.0, edge_strength=0.9):
    """SLIC superpixels -> region means -> snap to K-color palette -> optional edges."""
    rgb_f = img_as_float32(rgb)

    segments = slic(
        rgb_f,
        n_segments=n_segments,
        compactness=compactness,
        sigma=slic_sigma,
        start_label=0,
        channel_axis=-1
    )

    lab = rgb2lab(rgb_f)
    H, W, _ = lab.shape

    # Compute mean color in Lab per superpixel
    num_segments = segments.max() + 1
    seg_means = np.zeros((num_segments, 3), dtype=np.float32)
    # Efficient mean via sums
    for ch in range(3):
        sums = np.bincount(segments.ravel(), weights=lab[..., ch].ravel(), minlength=num_segments)
        counts = np.bincount(segments.ravel(), minlength=num_segments).clip(1)
        seg_means[:, ch] = sums / counts

    # Quantize superpixel means to K palette
    kmeans = MiniBatchKMeans(
        n_clusters=k, init="k-means++", batch_size=2048, max_iter=100, n_init="auto", random_state=RANDOM_STATE
    )
    palette_labels = kmeans.fit_predict(seg_means)
    palette_centers = kmeans.cluster_centers_

    # Paint each pixel by its superpixel's palette centroid
    lab_q = np.zeros_like(lab, dtype=np.float32)
    # Map label -> center once
    centers_map = palette_centers[palette_labels]
    lab_q = centers_map[segments]

    rgb_q = (lab2rgb(lab_q) * 255.0).clip(0, 255).astype(np.uint8)

    if add_edges:
        gray = rgb2gray(rgb_f)
        edges = canny(gray, sigma=edge_sigma)
        edges = dilation(edges)
        rgb_q = _overlay_edges(rgb_q, edges, strength=edge_strength)

    return rgb_q


def process_image(path):
    # Load, preserve alpha if present
    img = Image.open(path)
    has_alpha = (img.mode == "RGBA")
    if has_alpha:
        rgb = np.array(img)[..., :3]
        alpha = np.array(img)[..., 3]
    else:
        rgb = np.array(img.convert("RGB"))
        alpha = None

    # Save original size
    H0, W0 = rgb.shape[:2]

    # Downscale (coarser scale to kill fine details)
    if DOWNSCALE != 1.0:
        new_w = max(1, int(W0 * DOWNSCALE))
        new_h = max(1, int(H0 * DOWNSCALE))
        rgb_small = np.array(Image.fromarray(rgb).resize((new_w, new_h), Image.BICUBIC))
    else:
        rgb_small = rgb

    # TV denoise (suppress textures like hair strands, cloth weave)
    if TV_WEIGHT > 0:
        rgb_small = (denoise_tv_chambolle(rgb_small / 255.0, weight=TV_WEIGHT, channel_axis=-1) * 255).astype(np.uint8)

    # Choose pipeline
    if STYLE == "paint":
        out_small = painterly_superpixels(
            rgb_small,
            k=K_COLORS,
            n_segments=SEGMENTS,
            compactness=COMPACTNESS,
            slic_sigma=SLIC_SIGMA,
            add_edges=(not NO_EDGES),
            edge_sigma=EDGE_SIGMA,
            edge_strength=EDGE_STRENGTH,
        )
    else:
        out_small = painterly_poster(
            rgb_small,
            k=K_COLORS,
            bilateral_sigma_color=BILAT_SIGMA_COLOR,
            bilateral_sigma_spatial=BILAT_SIGMA_SPATIAL,
            post_median_radius=POST_MEDIAN_RADIUS,
            add_edges=(not NO_EDGES),
            edge_sigma=EDGE_SIGMA,
            edge_strength=EDGE_STRENGTH,
        )

    # Upscale back to original size if we downscaled
    if (out_small.shape[0], out_small.shape[1]) != (H0, W0):
        out_rgb = np.array(Image.fromarray(out_small).resize((W0, H0), Image.BICUBIC))
    else:
        out_rgb = out_small

    # Reattach alpha if needed
    if alpha is not None:
        out = np.dstack([out_rgb, alpha])
        mode = "RGBA"
    else:
        out = out_rgb
        mode = "RGB"

    # Save
    stem, _ = os.path.splitext(os.path.basename(path))
    out_name = f"{stem}{OUTPUT_SUFFIX}.png" if OUTPUT_FORMAT.upper() == "PNG" else f"{stem}{OUTPUT_SUFFIX.lower()}.{OUTPUT_FORMAT.lower()}"
    Image.fromarray(out, mode=mode).save(out_name, OUTPUT_FORMAT)
    print(f"Saved: {out_name}")


def find_images():
    files = []
    for ext in IMAGE_EXTS:
        files.extend(glob.glob(f"*{ext}"))
        files.extend(glob.glob(f"*{ext.upper()}"))
    # Exclude our own outputs
    files = [f for f in files if OUTPUT_SUFFIX not in os.path.splitext(f)[0].lower()]
    # Exclude this script
    script_name = os.path.basename(sys.argv[0])
    files = [f for f in files if os.path.basename(f) != script_name]
    return sorted(set(files))


def main():
    imgs = find_images()
    if not imgs:
        print("No input images found in current folder. Supported extensions:", ", ".join(IMAGE_EXTS))
        return
    print(f"Found {len(imgs)} image(s). Processing with STYLE={STYLE}, K={K_COLORS} ...")
    for p in imgs:
        try:
            process_image(p)
        except Exception as e:
            print(f"Error processing {p}: {e}")


if __name__ == "__main__":
    main()
