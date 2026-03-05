# quantize_painterly.py
import argparse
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

def _overlay_edges(rgb_uint8, edge_mask, strength=1.0):
    """Darken along edges; strength in [0,1]."""
    out = rgb_uint8.copy().astype(np.float32)
    # Darken edges by multiplying (1 - 0.7*strength)
    darken = (1.0 - 0.7 * strength)
    out[edge_mask] *= darken
    return out.clip(0, 255).astype(np.uint8)

def _median_per_channel(rgb_uint8, radius=1):
    """Fast denoise inside flat regions; works on uint8."""
    fp = disk(radius)
    out = np.empty_like(rgb_uint8)
    for c in range(3):
        try:
            # scikit-image >= 0.20
            out[..., c] = rank_median(rgb_uint8[..., c], footprint=fp)
        except TypeError:
            # scikit-image < 0.20
            out[..., c] = rank_median(rgb_uint8[..., c], selem=fp)
    return out


def painterly_poster(
    rgb, k=10, bilateral_sigma_color=0.08, bilateral_sigma_spatial=3,
    post_median_radius=1, add_edges=True, edge_mode="canny", edge_sigma=1.0, edge_strength=0.9
):
    print("[1/4] Applying edge-preserving smoothing...")
    # 1) Edge-preserving smoothing (RGB float32 in [0,1])
    rgb_f = img_as_float32(rgb)
    smooth = denoise_bilateral(
        rgb_f, sigma_color=bilateral_sigma_color, sigma_spatial=bilateral_sigma_spatial, channel_axis=-1
    )

    print("[2/4] Performing K-means clustering in Lab color space...")
    # 2) K-means in Lab
    lab = rgb2lab(smooth)
    H, W, _ = lab.shape
    X = lab.reshape(-1, 3).astype(np.float32)

    kmeans = MiniBatchKMeans(n_clusters=k, init="k-means++", batch_size=4096, max_iter=100, n_init="auto", random_state=0)
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_

    lab_q = centers[labels].reshape(H, W, 3)
    rgb_q = (lab2rgb(lab_q) * 255.0).clip(0, 255).astype(np.uint8)

    print("[3/4] Applying post median filter to flatten tiny specks...")
    # 3) Post median to flatten tiny specks
    if post_median_radius > 0:
        rgb_q = _median_per_channel(rgb_q, radius=post_median_radius)

    print("[4/4] Adding edges for stylization..." if add_edges else "[4/4] Skipping edge stylization.")
    # 4) Optional edges
    if add_edges:
        gray = rgb2gray(smooth)
        if edge_mode == "canny":
            edges = canny(gray, sigma=edge_sigma)
        else:
            # sobel gives float magnitude; threshold adaptively
            sob = sobel(gray)
            thr = np.percentile(sob, 75)  # stronger contours only
            edges = sob > thr
        edges = dilation(edges)  # slightly thicker lines
        rgb_q = _overlay_edges(rgb_q, edges, strength=edge_strength)

    return rgb_q

def painterly_superpixels(
    rgb, k=10, n_segments=1200, compactness=12.0,
    add_edges=True, edge_sigma=1.0, edge_strength=0.9
):
    print("[1/5] Generating superpixels...")
    # 1) Superpixels (on RGB float)
    rgb_f = img_as_float32(rgb)
    segments = slic(rgb_f, n_segments=n_segments, compactness=compactness, start_label=0, channel_axis=-1)

    print("[2/5] Calculating region means in Lab color space...")
    # 2) Region means (Lab for perceptual averaging)
    lab = rgb2lab(rgb_f)
    H, W, _ = lab.shape
    seg_ids = np.unique(segments)
    seg_means = np.zeros((seg_ids.size, 3), dtype=np.float32)
    for i, sid in enumerate(seg_ids):
        mask = (segments == sid)
        seg_means[i] = lab[mask].mean(axis=0)

    print("[3/5] Quantizing superpixel means to palette using K-means...")
    # 3) Snap superpixel means to a 10-color palette with K-means
    kmeans = MiniBatchKMeans(n_clusters=k, init="k-means++", batch_size=2048, max_iter=100, n_init="auto", random_state=0)
    palette_labels = kmeans.fit_predict(seg_means)
    palette_centers = kmeans.cluster_centers_

    print("[4/5] Painting each superpixel with its palette centroid...")
    # 4) Paint each superpixel with its palette centroid
    lab_q = np.zeros_like(lab)
    for i, sid in enumerate(seg_ids):
        lab_q[segments == sid] = palette_centers[palette_labels[i]]

    rgb_q = (lab2rgb(lab_q) * 255.0).clip(0, 255).astype(np.uint8)

    print("[5/5] Adding edges for stylization..." if add_edges else "[5/5] Skipping edge stylization.")
    # 5) Optional edges for stylization
    if add_edges:
        gray = rgb2gray(rgb_f)
        edges = canny(gray, sigma=edge_sigma)
        edges = dilation(edges)
        rgb_q = _overlay_edges(rgb_q, edges, strength=edge_strength)

    return rgb_q

def main():
    ap = argparse.ArgumentParser(description="Painterly color quantization (10 colors) with stylization options.")
    ap.add_argument("input", help="Input image path")
    ap.add_argument("output", help="Output image path")
    ap.add_argument("--k", type=int, default=10, help="Number of colors")
    ap.add_argument("--style", choices=["poster", "paint"], default="poster", help="Styling pipeline")
    ap.add_argument("--no_edges", action="store_true", help="Disable contour edges overlay")
    # Poster params
    ap.add_argument("--bilat_color", type=float, default=0.08, help="Bilateral sigma_color (~0.04–0.12)")
    ap.add_argument("--bilat_spatial", type=float, default=3.0, help="Bilateral sigma_spatial (pixels)")
    ap.add_argument("--median_radius", type=int, default=1, help="Post median radius (0 to disable)")
    # Superpixel params
    ap.add_argument("--segments", type=int, default=1200, help="SLIC superpixels (paint mode)")
    ap.add_argument("--compactness", type=float, default=12.0, help="SLIC compactness (paint mode)")
    # Edge params
    ap.add_argument("--edge_sigma", type=float, default=1.0, help="Edge detector sigma")
    ap.add_argument("--edge_strength", type=float, default=0.9, help="Edge darken strength [0..1]")
    args = ap.parse_args()

    print(f"Loading input image: {args.input}")
    img = Image.open(args.input).convert("RGB")
    rgb = np.array(img)

    print(f"Processing with style: {args.style}")
    if args.style == "poster":
        out = painterly_poster(
            rgb,
            k=args.k,
            bilateral_sigma_color=args.bilat_color,
            bilateral_sigma_spatial=args.bilat_spatial,
            post_median_radius=args.median_radius,
            add_edges=not args.no_edges,
            edge_sigma=args.edge_sigma,
            edge_strength=args.edge_strength,
        )
    else:
        out = painterly_superpixels(
            rgb,
            k=args.k,
            n_segments=args.segments,
            compactness=args.compactness,
            add_edges=not args.no_edges,
            edge_sigma=args.edge_sigma,
            edge_strength=args.edge_strength,
        )

    print(f"Saving output image: {args.output}")
    Image.fromarray(out, mode="RGB").save(args.output)

if __name__ == "__main__":
    main()
