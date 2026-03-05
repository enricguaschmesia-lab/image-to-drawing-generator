from __future__ import annotations

import argparse

from imdraw.core.config import PaletteConfig, PipelineConfig, PreprocessConfig, ResizeConfig, SegmentationConfig, StylizeConfig
from imdraw.core.pipeline import process_image_file


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Image to Drawing Generator - CLI")
    p.add_argument("input", help="Input image path")
    p.add_argument("output", help="Output image path")

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_alpha", action="store_true", help="Disable alpha preservation")

    p.add_argument("--processing_scale", type=float, default=1.0)
    p.add_argument("--processing_max_side", type=int, default=0, help="0 disables max-side limit")

    p.add_argument("--bilat_color", type=float, default=0.08)
    p.add_argument("--bilat_spatial", type=float, default=3.0)
    p.add_argument("--tv_weight", type=float, default=0.0)

    p.add_argument("--segments", type=int, default=1500)
    p.add_argument("--compactness", type=float, default=8.0)
    p.add_argument("--slic_sigma", type=float, default=0.0)

    p.add_argument("--k", type=int, default=18)
    p.add_argument("--auto_k", action="store_true")
    p.add_argument("--kmin", type=int, default=4)
    p.add_argument("--kmax", type=int, default=24)
    p.add_argument("--kstep", type=int, default=2)

    p.add_argument("--median_radius", type=int, default=1)
    p.add_argument("--no_edges", action="store_true")
    p.add_argument("--edge_mode", choices=["canny", "sobel"], default="canny")
    p.add_argument("--edge_sigma", type=float, default=1.0)
    p.add_argument("--edge_strength", type=float, default=0.9)
    p.add_argument("--edge_dilation_radius", type=int, default=1)
    return p


def config_from_args(args: argparse.Namespace) -> PipelineConfig:
    max_side = args.processing_max_side if args.processing_max_side > 0 else None
    return PipelineConfig(
        seed=args.seed,
        preserve_alpha=not args.no_alpha,
        resize=ResizeConfig(
            processing_scale=args.processing_scale,
            processing_max_side=max_side,
            upscale_back_to_original=True,
            resample_method="bicubic",
        ),
        preprocess=PreprocessConfig(
            bilateral_sigma_color=args.bilat_color,
            bilateral_sigma_spatial=args.bilat_spatial,
            tv_weight=args.tv_weight,
        ),
        segmentation=SegmentationConfig(
            n_segments=args.segments,
            compactness=args.compactness,
            slic_sigma=args.slic_sigma,
            enforce_connectivity=True,
        ),
        palette=PaletteConfig(
            k=args.k,
            auto_k=args.auto_k,
            kmin=args.kmin,
            kmax=args.kmax,
            kstep=args.kstep,
            batch_size=4096,
            max_iter=200,
            n_init="auto",
        ),
        stylize=StylizeConfig(
            median_radius=args.median_radius,
            add_edges=not args.no_edges,
            edge_mode=args.edge_mode,
            edge_sigma=args.edge_sigma,
            edge_strength=args.edge_strength,
            edge_dilation_radius=args.edge_dilation_radius,
            sobel_percentile=75.0,
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = config_from_args(args)

    def _progress(stage: str) -> None:
        print(stage)

    result = process_image_file(args.input, args.output, config=cfg, progress_callback=_progress)
    print(f"Saved: {result.output_path}")
    print(f"selected_k={result.selected_k}")
    print(f"timings={result.timings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

