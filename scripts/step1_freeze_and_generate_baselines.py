from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from skimage.restoration import denoise_tv_chambolle

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import quantize_paint_k as qpk
import quantize_script as qs

from imdraw.utils.io import deterministic_resize, load_image, save_image


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DATA_DIR = ROOT / "data"
OUTPUT_ROOT = ROOT / "outputs" / "baseline"
MANIFEST_PATH = OUTPUT_ROOT / "benchmark_manifest.json"
SUMMARY_PATH = OUTPUT_ROOT / "baseline_summary.json"


@dataclass(frozen=True)
class BaselineProfile:
    name: str
    params: dict[str, Any]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_images() -> list[Path]:
    files = [p for p in DATA_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
    files.sort(key=lambda p: p.name.lower())
    return files


def freeze_manifest(image_paths: list[Path]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for img_path in image_paths:
        with Image.open(img_path) as img:
            entries.append(
                {
                    "file_name": img_path.name,
                    "relative_path": str(img_path.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": sha256_file(img_path),
                    "width": img.width,
                    "height": img.height,
                    "mode": img.mode,
                    "format": img.format,
                    "bytes": img_path.stat().st_size,
                }
            )

    manifest = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT).replace("\\", "/"),
        "dataset_path": str(DATA_DIR.relative_to(ROOT)).replace("\\", "/"),
        "image_count": len(entries),
        "images": entries,
    }
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_quantize_script_baseline(rgb: np.ndarray) -> np.ndarray:
    h0, w0 = rgb.shape[:2]

    if qs.DOWNSCALE != 1.0:
        new_w = max(1, int(w0 * qs.DOWNSCALE))
        new_h = max(1, int(h0 * qs.DOWNSCALE))
        rgb_small = deterministic_resize(rgb, (new_w, new_h), method="bicubic")
    else:
        rgb_small = rgb

    if qs.TV_WEIGHT > 0:
        rgb_small = (denoise_tv_chambolle(rgb_small / 255.0, weight=qs.TV_WEIGHT, channel_axis=-1) * 255).astype(
            np.uint8
        )

    if qs.STYLE == "paint":
        out_small = qs.painterly_superpixels(
            rgb_small,
            k=qs.K_COLORS,
            n_segments=qs.SEGMENTS,
            compactness=qs.COMPACTNESS,
            slic_sigma=qs.SLIC_SIGMA,
            add_edges=(not qs.NO_EDGES),
            edge_sigma=qs.EDGE_SIGMA,
            edge_strength=qs.EDGE_STRENGTH,
        )
    else:
        out_small = qs.painterly_poster(
            rgb_small,
            k=qs.K_COLORS,
            bilateral_sigma_color=qs.BILAT_SIGMA_COLOR,
            bilateral_sigma_spatial=qs.BILAT_SIGMA_SPATIAL,
            post_median_radius=qs.POST_MEDIAN_RADIUS,
            add_edges=(not qs.NO_EDGES),
            edge_sigma=qs.EDGE_SIGMA,
            edge_strength=qs.EDGE_STRENGTH,
        )

    if (out_small.shape[0], out_small.shape[1]) != (h0, w0):
        return deterministic_resize(out_small, (w0, h0), method="bicubic")
    return out_small


def run_quantize_paint_k_baseline(rgb: np.ndarray, profile: BaselineProfile) -> tuple[np.ndarray, int]:
    params = profile.params
    chosen_k = int(params["k"])

    if chosen_k <= 0:
        chosen_k = int(
            qpk._auto_k_for_paint(
                rgb_uint8=rgb,
                kmin=int(params["kmin"]),
                kmax=int(params["kmax"]),
                kstep=int(params["kstep"]),
                n_segments=int(params["segments"]),
                compactness=float(params["compactness"]),
                bilateral_sigma_color=float(params["bilat_color"]),
                bilateral_sigma_spatial=float(params["bilat_spatial"]),
                median_radius=int(params["median_radius"]),
                add_edges=not bool(params["no_edges"]),
                edge_sigma=float(params["edge_sigma"]),
                edge_strength=float(params["edge_strength"]),
            )
        )

    out = qpk._paint_pipeline(
        rgb_uint8=rgb,
        k=chosen_k,
        n_segments=int(params["segments"]),
        compactness=float(params["compactness"]),
        add_edges=not bool(params["no_edges"]),
        edge_sigma=float(params["edge_sigma"]),
        edge_strength=float(params["edge_strength"]),
        median_radius=int(params["median_radius"]),
        bilateral_sigma_color=float(params["bilat_color"]),
        bilateral_sigma_spatial=float(params["bilat_spatial"]),
    )
    return out, chosen_k


def main() -> None:
    image_paths = collect_images()
    if len(image_paths) < 15:
        raise RuntimeError(f"Expected at least 15 images in {DATA_DIR}, found {len(image_paths)}.")

    manifest = freeze_manifest(image_paths)

    quantize_script_profile = BaselineProfile(
        name="quantize_script_default_paint",
        params={
            "STYLE": qs.STYLE,
            "K_COLORS": qs.K_COLORS,
            "SEGMENTS": qs.SEGMENTS,
            "COMPACTNESS": qs.COMPACTNESS,
            "SLIC_SIGMA": qs.SLIC_SIGMA,
            "DOWNSCALE": qs.DOWNSCALE,
            "TV_WEIGHT": qs.TV_WEIGHT,
            "NO_EDGES": qs.NO_EDGES,
            "EDGE_SIGMA": qs.EDGE_SIGMA,
            "EDGE_STRENGTH": qs.EDGE_STRENGTH,
            "BILAT_SIGMA_COLOR": qs.BILAT_SIGMA_COLOR,
            "BILAT_SIGMA_SPATIAL": qs.BILAT_SIGMA_SPATIAL,
            "POST_MEDIAN_RADIUS": qs.POST_MEDIAN_RADIUS,
            "RANDOM_STATE": qs.RANDOM_STATE,
        },
    )

    # Keep qpk auto-k practical and deterministic.
    quantize_paint_k_profile = BaselineProfile(
        name="quantize_paint_k_auto_practical_bounds",
        params={
            "k": 0,
            "segments": 1500,
            "compactness": 8.0,
            "bilat_color": 0.08,
            "bilat_spatial": 3.0,
            "median_radius": 1,
            "no_edges": False,
            "edge_sigma": 1.0,
            "edge_strength": 0.9,
            "kmin": 4,
            "kmax": 24,
            "kstep": 2,
            "random_state": 0,
        },
    )

    qs_out_dir = OUTPUT_ROOT / "quantize_script"
    qpk_out_dir = OUTPUT_ROOT / "quantize_paint_k"
    cfg_dir = OUTPUT_ROOT / "configs"
    qs_out_dir.mkdir(parents=True, exist_ok=True)
    qpk_out_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    qsk_hash = sha256_file(ROOT / "quantize_script.py")
    qpk_hash = sha256_file(ROOT / "quantize_paint_k.py")

    np.random.seed(0)
    summary_records: list[dict[str, Any]] = []

    for idx, img_path in enumerate(image_paths, start=1):
        print(f"[{idx}/{len(image_paths)}] Processing {img_path.name}")
        loaded = load_image(img_path, preserve_alpha=True, apply_exif_orientation=True)
        input_hash = sha256_file(img_path)
        run_id = f"{img_path.stem}_{input_hash[:8]}"
        qs_output_path = qs_out_dir / f"{run_id}.png"
        qpk_output_path = qpk_out_dir / f"{run_id}.png"
        qs_cfg_path = cfg_dir / f"{run_id}__quantize_script.json"
        qpk_cfg_path = cfg_dir / f"{run_id}__quantize_paint_k.json"

        already_done = (
            qs_output_path.exists() and qpk_output_path.exists() and qs_cfg_path.exists() and qpk_cfg_path.exists()
        )
        if already_done:
            print(f"  - Skipping (already generated): {run_id}")
            qpk_cfg = json.loads(qpk_cfg_path.read_text(encoding="utf-8"))
            summary_records.append(
                {
                    "id": run_id,
                    "input_file_name": img_path.name,
                    "input_sha256": input_hash,
                    "quantize_script_output": str(qs_output_path.relative_to(ROOT)).replace("\\", "/"),
                    "quantize_paint_k_output": str(qpk_output_path.relative_to(ROOT)).replace("\\", "/"),
                    "quantize_paint_k_selected_k": int(qpk_cfg.get("resolved", {}).get("selected_k", -1)),
                }
            )
            continue

        # Baseline from quantize_script.py
        out_qs = run_quantize_script_baseline(loaded.rgb)
        save_image(qs_output_path, out_qs, alpha=loaded.alpha, metadata=loaded.metadata, format_hint="PNG")

        qs_cfg = {
            "profile": quantize_script_profile.name,
            "input": {
                "file_name": img_path.name,
                "relative_path": str(img_path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": input_hash,
            },
            "source_script": {"path": "quantize_script.py", "sha256": qsk_hash},
            "params": quantize_script_profile.params,
            "output": {
                "relative_path": str(qs_output_path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(qs_output_path),
            },
        }
        qs_cfg_path.write_text(json.dumps(qs_cfg, indent=2), encoding="utf-8")

        # Baseline from quantize_paint_k.py
        out_qpk, selected_k = run_quantize_paint_k_baseline(loaded.rgb, quantize_paint_k_profile)
        save_image(qpk_output_path, out_qpk, alpha=loaded.alpha, metadata=loaded.metadata, format_hint="PNG")

        qpk_cfg = {
            "profile": quantize_paint_k_profile.name,
            "input": {
                "file_name": img_path.name,
                "relative_path": str(img_path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": input_hash,
            },
            "source_script": {"path": "quantize_paint_k.py", "sha256": qpk_hash},
            "params": quantize_paint_k_profile.params,
            "resolved": {"selected_k": selected_k},
            "output": {
                "relative_path": str(qpk_output_path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256_file(qpk_output_path),
            },
        }
        qpk_cfg_path.write_text(json.dumps(qpk_cfg, indent=2), encoding="utf-8")

        summary_records.append(
            {
                "id": run_id,
                "input_file_name": img_path.name,
                "input_sha256": input_hash,
                "quantize_script_output": str(qs_output_path.relative_to(ROOT)).replace("\\", "/"),
                "quantize_paint_k_output": str(qpk_output_path.relative_to(ROOT)).replace("\\", "/"),
                "quantize_paint_k_selected_k": selected_k,
            }
        )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "manifest_path": str(MANIFEST_PATH.relative_to(ROOT)).replace("\\", "/"),
        "image_count": manifest["image_count"],
        "records": summary_records,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done. Manifest: {MANIFEST_PATH}")
    print(f"Done. Summary: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
