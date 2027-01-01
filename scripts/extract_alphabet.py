"""CLI entrypoint for extracting ASL Alphabet single-hand landmarks."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from sanket.alphabet import extract_alphabet, parse_class_list
from sanket.config import (
    ASL_ALPHABET_TRAIN_DIR,
    DATA_DIR,
    DEFAULT_DET_CONFIDENCE,
    MP_MODELS_DIR,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract 63-dim single-hand landmarks from ASL Alphabet images."
    )
    parser.add_argument(
        "--src",
        type=Path,
        default=ASL_ALPHABET_TRAIN_DIR,
        help="Path to asl_alphabet_train folder (default: config.ASL_ALPHABET_TRAIN_DIR).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DATA_DIR / "alphabet_data",
        help="Output directory (default: data/alphabet_data).",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=300,
        help="Number of random images to sample per class (default: 300).",
    )
    parser.add_argument(
        "--target-found",
        type=int,
        default=None,
        help="If set, sample in seeded order until N hands are found per class (default: off).",
    )
    parser.add_argument(
        "--upscale",
        type=float,
        default=1.0,
        help="Resize images by factor F with INTER_CUBIC before detection (default: 1.0).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Classes to extract, space- or comma-separated (default: A-Z only).",
    )
    parser.add_argument(
        "--det",
        type=float,
        default=DEFAULT_DET_CONFIDENCE,
        help="MediaPipe hand detection and presence confidence (default: 0.5).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MP_MODELS_DIR,
        help="Directory containing hand_landmarker.task (default: mp_models).",
    )
    parser.add_argument(
        "--store-raw",
        action="store_true",
        help="Also save landmarks_img and landmarks_world to alphabet_landmarks_raw.npz.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List sampled counts without running MediaPipe or writing files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run ASL Alphabet landmark extraction."""
    args = parse_args(argv)
    if args.per_class <= 0:
        raise ValueError("--per-class must be >= 1")
    if args.target_found is not None and args.target_found <= 0:
        raise ValueError("--target-found must be >= 1")
    if args.upscale <= 0:
        raise ValueError("--upscale must be > 0")
    classes = parse_class_list(args.classes)
    extract_alphabet(
        src_dir=args.src,
        out_dir=args.out,
        classes=classes,
        per_class=args.per_class,
        target_found=args.target_found,
        upscale=args.upscale,
        det=args.det,
        seed=args.seed,
        model_dir=args.model_dir,
        store_raw=args.store_raw,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
