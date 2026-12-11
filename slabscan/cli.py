"""Command line: `python -m slabscan [options]`."""
import argparse
from pathlib import Path

import cv2

from . import edges, export, rectify, viz
from .config import load_config


def run(image, cfg, segmenter):
    """Run all stages on a BGR image. Returns a dict with every intermediate result."""
    corners = rectify.find_mat_corners(image, cfg.hsv_lower, cfg.hsv_upper, cfg.detect_height)
    warped, _ = rectify.warp_to_mat(image, corners, cfg.out_size)
    mask = segmenter(warped)
    sides = edges.split_sides(edges.outline(mask, cfg.simplify_ratio))
    return {"corners": corners, "warped": warped, "mask": mask, "sides": sides,
            "diagnostic": viz.overlay(warped, mask, sides)}


def process_image(path, cfg, segmenter, interactive=False):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    r = run(image, cfg, segmenter)
    diag = r["diagnostic"]
    export.write_outputs(cfg.output_dir, Path(path).stem, r["warped"], r["mask"], r["sides"], cfg, diagnostic=diag)
    if interactive:
        viz.show(diag)


def main(argv=None):
    p = argparse.ArgumentParser(prog="slabscan", description=__doc__)
    p.add_argument("inputs", nargs="*", help="Image files (default: every image in input_dir)")
    p.add_argument("-c", "--config", help="YAML config overriding defaults (see config.example.yaml)")
    p.add_argument("-o", "--output-dir")
    p.add_argument("--show", action="store_true", help="Open the diagnostic window per image")
    p.add_argument("--unwarp-only", action="store_true",
                   help="Only rectify to the mat and save <name>_unwarped.jpg (no SAM needed)")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.output_dir:
        cfg.output_dir = args.output_dir
    paths = [Path(x) for x in args.inputs] or sorted(
        f for f in Path(cfg.input_dir).iterdir() if f.suffix.lower() in cfg.extensions)
    if not paths:
        print(f"No images found in {cfg.input_dir}")
        return 1

    if args.unwarp_only:
        out = Path(cfg.output_dir); out.mkdir(parents=True, exist_ok=True)
        for path in paths:
            image = cv2.imread(str(path))
            corners = rectify.find_mat_corners(image, cfg.hsv_lower, cfg.hsv_upper, cfg.detect_height)
            warped, _ = rectify.warp_to_mat(image, corners, cfg.out_size)
            cv2.imwrite(str(out / f"{path.stem}_unwarped.jpg"), warped)
            print(f"ok    {path.name}")
        return 0

    from .segment import SlabSegmenter
    segmenter = SlabSegmenter(cfg.sam_model, cfg.sam_checkpoint)
    print(f"SAM {cfg.sam_model} on {segmenter.device}")

    failures = 0
    for path in paths:
        try:
            process_image(path, cfg, segmenter, interactive=args.show)
            print(f"ok    {path.name}")
        except Exception as e:  # keep going through the batch
            failures += 1
            print(f"FAIL  {path.name}: {e}")
    return 1 if failures else 0
