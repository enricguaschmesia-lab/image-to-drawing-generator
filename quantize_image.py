# quantize_image.py
import argparse
import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from skimage.color import rgb2lab, lab2rgb

def quantize_image(in_path, out_path, k=10, batch=4096, max_iter=100, preserve_alpha=True):
    # --- load image ---
    img = Image.open(in_path).convert("RGBA" if preserve_alpha else "RGB")
    arr = np.array(img)
    if preserve_alpha and arr.shape[2] == 4:
        rgb = arr[..., :3]
        alpha = arr[..., 3]
    else:
        rgb = arr[..., :3]
        alpha = None

    # --- to float [0,1], then to Lab for perceptual clustering ---
    rgb_f = (rgb / 255.0).astype(np.float32)
    lab = rgb2lab(rgb_f)  # shape (H, W, 3), floats

    H, W, C = lab.shape
    X = lab.reshape(-1, C)

    # --- MiniBatchKMeans for speed/memory ---
    kmeans = MiniBatchKMeans(
        n_clusters=k,
        init="k-means++",
        batch_size=batch,
        max_iter=max_iter,
        n_init="auto",
        random_state=0,
        verbose=0,
    )
    labels = kmeans.fit_predict(X)
    centers = kmeans.cluster_centers_

    # --- replace each pixel with its centroid in Lab ---
    lab_q = centers[labels].reshape(H, W, 3)

    # --- back to RGB [0,1] then [0,255] ---
    rgb_q = (lab2rgb(lab_q) * 255.0).clip(0, 255).astype(np.uint8)

    if alpha is not None:
        out = np.dstack([rgb_q, alpha])
        mode = "RGBA"
    else:
        out = rgb_q
        mode = "RGB"

    Image.fromarray(out, mode=mode).save(out_path)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Reduce an image to K colors via K-means.")
    p.add_argument("input", help="Input image path")
    p.add_argument("output", help="Output image path")
    p.add_argument("--k", type=int, default=10, help="Number of colors (clusters)")
    p.add_argument("--batch", type=int, default=4096, help="Mini-batch size")
    p.add_argument("--max_iter", type=int, default=100, help="Max iterations")
    p.add_argument("--no_alpha", action="store_true", help="Do not preserve alpha channel")
    args = p.parse_args()

    quantize_image(
        args.input,
        args.output,
        k=args.k,
        batch=args.batch,
        max_iter=args.max_iter,
        preserve_alpha=not args.no_alpha,
    )
