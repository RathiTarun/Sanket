"""Single-hand ASL Alphabet landmark extraction and normalization.

Pure NumPy normalization and sampling helpers do not import MediaPipe or OpenCV.
MediaPipe and OpenCV are imported lazily inside the functions that need them.
"""

import json
import logging
import random
import string
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sanket.config import (
    DEFAULT_DET_CONFIDENCE,
    HAND_FEATURE_DIM,
    HAND_MODEL_FILE,
    HAND_MODEL_URL,
    MP_MODELS_DIR,
)
from sanket.features import ensure_model

logger = logging.getLogger(__name__)

DEFAULT_ALPHABET_CLASSES: tuple[str, ...] = tuple(string.ascii_uppercase)
IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
NORMALIZATION_SPEC: str = (
    "21 hand landmarks in pixels (x*w, y*h, z*w); subtract wrist (landmark 0); "
    "divide by Euclidean distance from wrist (0) to middle-finger MCP (9); "
    "zero vector returned if distance <= 1e-6"
)

# Standard 21-point MediaPipe hand skeleton connections (no mp.solutions dependency).
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (5, 9), (9, 10), (10, 11), (11, 12),   # middle
    (9, 13), (13, 14), (14, 15), (15, 16), # ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # pinky & palm
)


def parse_class_list(raw: str | Sequence[str] | None) -> list[str]:
    """Parse comma- or space-separated class names, defaulting to A-Z."""
    if raw is None:
        return list(DEFAULT_ALPHABET_CLASSES)
    if isinstance(raw, str):
        items = [part.strip() for part in raw.split(",") if part.strip()]
    else:
        items = []
        for entry in raw:
            items.extend(part.strip() for part in str(entry).split(",") if part.strip())
    if not items:
        raise ValueError("Class list cannot be empty")
    expanded: list[str] = []
    for item in items:
        if item.upper() == "A-Z":
            expanded.extend(DEFAULT_ALPHABET_CLASSES)
        else:
            expanded.append(item)
    return expanded


def normalize_single_hand(hand_pts_px: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize `(21, 3)` hand landmarks relative to wrist and middle-finger MCP distance.

    Returns a length-63 float32 vector. If the wrist-to-MCP distance is `<= eps`,
    returns a zero vector instead of dividing by zero.
    """
    pts = np.asarray(hand_pts_px, dtype=np.float32)
    if pts.shape != (21, 3):
        raise ValueError(f"Expected hand points shape (21, 3), got {pts.shape}")
    rel = pts - pts[0]
    scale = float(np.linalg.norm(rel[9]))
    if scale <= eps:
        return np.zeros(HAND_FEATURE_DIM, dtype=np.float32)
    return (rel / scale).astype(np.float32).flatten()


def sample_class_images(
    src_dir: Path,
    classes: Sequence[str],
    per_class: int,
    seed: int = 0,
) -> dict[str, list[Path]]:
    """Deterministically sample up to `per_class` images per class directory."""
    src_dir = Path(src_dir)
    rng = random.Random(seed)
    sampled: dict[str, list[Path]] = {}
    for cls in classes:
        cls_dir = src_dir / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Class directory not found: {cls_dir}")
        images = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            raise FileNotFoundError(f"No images found in {cls_dir}")
        if per_class >= len(images):
            sampled[cls] = list(images)
        else:
            sampled[cls] = rng.sample(images, k=per_class)
    return sampled


def ordered_class_pool(
    src_dir: Path,
    classes: Sequence[str],
    seed: int = 0,
) -> dict[str, list[Path]]:
    """Return a reproducibly shuffled full image pool for each class directory."""
    src_dir = Path(src_dir)
    rng = random.Random(seed)
    pools: dict[str, list[Path]] = {}
    for cls in classes:
        cls_dir = src_dir / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Class directory not found: {cls_dir}")
        images = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not images:
            raise FileNotFoundError(f"No images found in {cls_dir}")
        pool = list(images)
        rng.shuffle(pool)
        pools[cls] = pool
    return pools


def collect_class_samples(
    paths: Sequence[Path],
    detect_fn: Any,
    target_found: int | None = None,
) -> tuple[list[tuple[Path, Any]], int]:
    """Iterate `paths` calling `detect_fn(path)` until `target_found` hits or exhausted.

    Returns `(detections, tried)` where `detections` is a list of `(path, result)`
    for every call where `detect_fn(path)` did not return `None`.
    """
    detections: list[tuple[Path, Any]] = []
    tried = 0
    for path in paths:
        if target_found is not None and len(detections) >= target_found:
            break
        tried += 1
        result = detect_fn(path)
        if result is None:
            continue
        detections.append((path, result))
    return detections, tried


def next_timestamp_ms(last_ms: int | None, now_s: float) -> int:
    """Convert monotonic seconds to a strictly increasing integer millisecond timestamp.

    MediaPipe `detect_for_video` rejects non-increasing timestamps.
    """
    ms = int(round(float(now_s) * 1000.0))
    if last_ms is not None and ms <= last_ms:
        return last_ms + 1
    return ms


def make_single_hand_landmarker(
    det: float = DEFAULT_DET_CONFIDENCE,
    pres: float | None = None,
    model_dir: Path = MP_MODELS_DIR,
    *,
    tracking: bool = False,
    return_mode: bool = False,
) -> tuple[Any, Any] | tuple[Any, Any, str]:
    """Create a MediaPipe Tasks HandLandmarker configured for single-hand mode.

    When `tracking=True`, attempts `RunningMode.VIDEO` (for `detect_for_video`
    with monotonic millisecond timestamps) and falls back cleanly to IMAGE mode
    if VIDEO mode is unsupported in this MediaPipe build.
    """
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    pres_conf = det if pres is None else pres
    print("python", sys.version.split()[0], "| mediapipe", mp.__version__)
    hand_path = ensure_model(HAND_MODEL_URL, model_dir=model_dir)

    def build(running_mode: str | None) -> Any:
        kwargs: dict[str, Any] = {
            "base_options": mp_tasks.BaseOptions(model_asset_path=str(hand_path)),
            "num_hands": 1,
            "min_hand_detection_confidence": det,
            "min_hand_presence_confidence": pres_conf,
        }
        if running_mode == "VIDEO":
            kwargs["running_mode"] = vision.RunningMode.VIDEO
            kwargs["min_tracking_confidence"] = pres_conf
        elif running_mode == "IMAGE":
            kwargs["running_mode"] = vision.RunningMode.IMAGE
        return vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(**kwargs)
        )

    active_mode = "IMAGE"
    if tracking:
        try:
            hands = build("VIDEO")
            active_mode = "VIDEO"
        except Exception as exc:
            msg = (
                f"WARNING: VIDEO tracking mode is unsupported/failed ({exc!r}); "
                "falling back to IMAGE mode."
            )
            logger.warning(msg)
            print(msg)
            try:
                hands = build("IMAGE")
            except Exception as exc2:
                logger.warning("Creating HandLandmarker with IMAGE mode failed: %r -> retrying", exc2)
                hands = build(None)
    else:
        try:
            hands = build("IMAGE")
        except Exception as exc:
            logger.warning("Creating HandLandmarker with running_mode failed: %r -> retrying", exc)
            hands = build(None)

    blank = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((200, 200, 3), np.uint8))
    if active_mode == "VIDEO":
        hr = hands.detect_for_video(blank, 0)
    else:
        hr = hands.detect(blank)
    print(f"smoke test OK ({active_mode}): {type(hr).__name__} {len(hr.hand_landmarks)}")
    if return_mode:
        return mp, hands, active_mode
    return mp, hands


def _extract_raw_landmarks(
    result: Any,
    lms: Sequence[Any],
    frame_w: int,
    frame_h: int,
) -> dict[str, Any]:
    """Build raw image/world landmark dict from a MediaPipe HandLandmarkerResult."""
    landmarks_img = np.array([[lm.x, lm.y, lm.z] for lm in lms], dtype=np.float32)
    world_lists = getattr(result, "hand_world_landmarks", None)
    if world_lists and world_lists[0]:
        landmarks_world = np.array(
            [[lm.x, lm.y, lm.z] for lm in world_lists[0]],
            dtype=np.float32,
        )
        has_world = True
    else:
        landmarks_world = np.zeros((21, 3), dtype=np.float32)
        has_world = False
    return {
        "landmarks_img": landmarks_img,
        "landmarks_world": landmarks_world,
        "has_world": has_world,
        "frame_w": int(frame_w),
        "frame_h": int(frame_h),
    }


def detect_hand_in_rgb(
    rgb: np.ndarray,
    mp: Any,
    hands: Any,
    *,
    return_raw: bool = False,
    timestamp_ms: int | None = None,
) -> (
    tuple[np.ndarray, np.ndarray, str, float]
    | tuple[np.ndarray, np.ndarray, str, float, dict[str, Any]]
    | None
):
    """Detect a single hand in an RGB image (or video frame if `timestamp_ms` is set).

    Returns `(features_63, pts_px_21x3, handedness_label, handedness_score)`
    (plus raw landmark dict when `return_raw=True`), or `None`.
    """
    h, w = rgb.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    if timestamp_ms is not None:
        result = hands.detect_for_video(mp_img, int(timestamp_ms))
    else:
        result = hands.detect(mp_img)
    if not result.hand_landmarks:
        return None
    lms = result.hand_landmarks[0]
    pts_px = np.array([[lm.x * w, lm.y * h, lm.z * w] for lm in lms], dtype=np.float32)
    features = normalize_single_hand(pts_px)
    if result.handedness and result.handedness[0]:
        label = str(result.handedness[0][0].category_name)
        score = float(result.handedness[0][0].score)
    else:
        label = "Unknown"
        score = 0.0
    if return_raw:
        return features, pts_px, label, score, _extract_raw_landmarks(result, lms, w, h)
    return features, pts_px, label, score


def extract_single_hand_features(
    rgb: np.ndarray,
    hands: Any,
    mp: Any = None,
    *,
    return_landmarks: bool = False,
    return_raw: bool = False,
    timestamp_ms: int | None = None,
) -> (
    tuple[np.ndarray | None, str, float]
    | tuple[np.ndarray | None, np.ndarray | None, str, float]
    | tuple[np.ndarray | None, np.ndarray | None, str, float, dict[str, Any] | None]
):
    """Extract normalized 63-dim single-hand features from an RGB frame.

    Single shared code path used by alphabet extraction, the webcam recorder,
    and the live app. When `return_landmarks=False` and `return_raw=False`
    (default), returns `(features_63_or_None, handedness_label, handedness_score)`.
    When `return_raw=True`, returns
    `(features_63_or_None, pts_px_21x3_or_None, handedness_label, handedness_score, raw_dict_or_None)`.
    """
    if mp is None:
        import mediapipe as mp  # lazy import

    det_res = detect_hand_in_rgb(rgb, mp, hands, return_raw=return_raw, timestamp_ms=timestamp_ms)
    if det_res is None:
        if return_raw:
            return None, None, "", 0.0, None
        if return_landmarks:
            return None, None, "", 0.0
        return None, "", 0.0
    if return_raw:
        feat, pts_px, label, score, raw = det_res
        return feat, pts_px, label, score, raw
    feat, pts_px, label, score = det_res
    if return_landmarks:
        return feat, pts_px, label, score
    return feat, label, score


def extract_alphabet(
    src_dir: Path,
    out_dir: Path,
    *,
    classes: Sequence[str] = DEFAULT_ALPHABET_CLASSES,
    per_class: int = 300,
    target_found: int | None = None,
    upscale: float = 1.0,
    det: float = DEFAULT_DET_CONFIDENCE,
    seed: int = 0,
    model_dir: Path = MP_MODELS_DIR,
    store_raw: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Sample ASL Alphabet images, extract 63-dim hand landmarks, and save dataset files."""
    if upscale <= 0:
        raise ValueError("--upscale must be > 0")
    if target_found is not None and target_found <= 0:
        raise ValueError("--target-found must be >= 1")

    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    ordered_classes = sorted(classes)
    if target_found is None:
        sampled = sample_class_images(src_dir, ordered_classes, per_class=per_class, seed=seed)
        plan_desc = f"per_class: {per_class} | total images: {sum(len(v) for v in sampled.values())}"
    else:
        sampled = ordered_class_pool(src_dir, ordered_classes, seed=seed)
        plan_desc = (
            f"target_found: {target_found} | "
            f"total pool: {sum(len(v) for v in sampled.values())}"
        )

    total_planned = sum(len(v) for v in sampled.values())
    print(
        f"Source: {src_dir} | classes: {len(ordered_classes)} | "
        f"{plan_desc} | upscale={upscale} | det={det} | seed={seed}"
    )
    if dry_run:
        for cls in ordered_classes:
            print(f"  {cls}: {len(sampled[cls])} images available")
        return {
            "classes": ordered_classes,
            "total_planned": total_planned,
            "target_found": target_found,
            "upscale": float(upscale),
            "dry_run": True,
        }

    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    mp, hands = make_single_hand_landmarker(det=det, pres=det, model_dir=model_dir)

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    source_files: list[str] = []
    handedness_list: list[str] = []
    handedness_scores: list[float] = []
    raw_img_list: list[np.ndarray] = []
    raw_world_list: list[np.ndarray] = []
    raw_w_list: list[int] = []
    raw_h_list: list[int] = []
    report_rows: list[dict[str, Any]] = []
    label_to_id = {cls: i for i, cls in enumerate(ordered_classes)}

    def _detect_path(img_path: Path) -> tuple[np.ndarray, str, float, dict[str, Any] | None] | None:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            logger.warning("Failed to read image: %s", img_path)
            return None
        if upscale != 1.0:
            bgr = cv2.resize(
                bgr,
                None,
                fx=upscale,
                fy=upscale,
                interpolation=cv2.INTER_CUBIC,
            )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if store_raw:
            feat, _pts_px, hd_label, hd_score, raw = extract_single_hand_features(
                rgb, hands, mp=mp, return_raw=True
            )
            if feat is None:
                return None
            return feat, hd_label, hd_score, raw
        feat, hd_label, hd_score = extract_single_hand_features(rgb, hands, mp=mp)
        if feat is None:
            return None
        return feat, hd_label, hd_score, None

    try:
        t_start = time.monotonic()
        total_classes = len(ordered_classes)
        for cls_idx, cls in enumerate(ordered_classes, start=1):
            paths = sampled[cls]
            detections, tried = collect_class_samples(
                paths,
                _detect_path,
                target_found=target_found,
            )
            hd_counter: Counter[str] = Counter()
            for img_path, det_res in detections:
                feat, hd_label, hd_score, raw = det_res
                X_list.append(feat)
                y_list.append(label_to_id[cls])
                source_files.append(f"{cls}/{img_path.name}")
                handedness_list.append(hd_label)
                handedness_scores.append(hd_score)
                if store_raw and raw is not None:
                    raw_img_list.append(raw["landmarks_img"])
                    raw_world_list.append(raw["landmarks_world"])
                    raw_w_list.append(raw["frame_w"])
                    raw_h_list.append(raw["frame_h"])
                hd_counter[hd_label] += 1

            found = len(detections)
            rate = (found / tried) if tried > 0 else 0.0
            elapsed = time.monotonic() - t_start
            avg_per_cls = elapsed / cls_idx
            eta_s = avg_per_cls * (total_classes - cls_idx)
            print(
                f"[{cls_idx:2d}/{total_classes}] {cls}: found {found}/{tried} "
                f"({rate * 100:.1f}%) | elapsed {elapsed / 60:.1f}m | ETA {eta_s / 60:.1f}m",
                flush=True,
            )
            other_cnt = sum(
                cnt for lbl, cnt in hd_counter.items() if lbl not in ("Left", "Right")
            )
            report_rows.append(
                {
                    "class": cls,
                    "tried": tried,
                    "found": found,
                    "rate": round(rate, 4),
                    "left_count": int(hd_counter.get("Left", 0)),
                    "right_count": int(hd_counter.get("Right", 0)),
                    "other_count": int(other_cnt),
                }
            )
    finally:
        hands.close()

    report_df = pd.DataFrame(report_rows)
    total_tried = int(report_df["tried"].sum())
    total_found = int(report_df["found"].sum())
    overall_rate = (total_found / total_tried) if total_tried > 0 else 0.0

    print("\n=== Detection rate & handedness table ===")
    print(report_df.to_string(index=False))
    print(
        f"\nOVERALL: found {total_found}/{total_tried} "
        f"({overall_rate * 100:.1f}%) | "
        f"Left={int(report_df['left_count'].sum())} "
        f"Right={int(report_df['right_count'].sum())} "
        f"Other={int(report_df['other_count'].sum())}"
    )

    X_arr = (
        np.stack(X_list).astype(np.float32)
        if X_list
        else np.zeros((0, HAND_FEATURE_DIM), dtype=np.float32)
    )
    y_arr = np.array(y_list, dtype=np.int64)
    class_names_arr = np.array(ordered_classes)
    source_files_arr = np.array(source_files)
    handedness_arr = np.array(handedness_list)
    handedness_score_arr = np.array(handedness_scores, dtype=np.float32)

    np.savez_compressed(
        out_dir / "alphabet_landmarks.npz",
        X=X_arr,
        y=y_arr,
        class_names=class_names_arr,
        source_files=source_files_arr,
        handedness=handedness_arr,
        handedness_score=handedness_score_arr,
    )
    if store_raw:
        img_arr = (
            np.stack(raw_img_list).astype(np.float32)
            if raw_img_list
            else np.zeros((0, 21, 3), dtype=np.float32)
        )
        world_arr = (
            np.stack(raw_world_list).astype(np.float32)
            if raw_world_list
            else np.zeros((0, 21, 3), dtype=np.float32)
        )
        np.savez_compressed(
            out_dir / "alphabet_landmarks_raw.npz",
            landmarks_img=img_arr,
            landmarks_world=world_arr,
            frame_w=np.array(raw_w_list, dtype=np.int32),
            frame_h=np.array(raw_h_list, dtype=np.int32),
            source_files=source_files_arr,
            y=y_arr,
            class_names=class_names_arr,
            format_version=np.array(2, dtype=np.int32),
        )
        print(f"Saved raw landmarks -> {out_dir / 'alphabet_landmarks_raw.npz'}")
    with (out_dir / "labels.json").open("w", encoding="utf-8") as fh:
        json.dump(label_to_id, fh, indent=2)

    spec: dict[str, Any] = {
        "mediapipe_version": str(mp.__version__),
        "api": "tasks (HandLandmarker)",
        "model_file": HAND_MODEL_FILE,
        "num_hands": 1,
        "det_confidence": float(det),
        "pres_confidence": float(det),
        "upscale": float(upscale),
        "feature_dim": HAND_FEATURE_DIM,
        "normalization": NORMALIZATION_SPEC,
        "per_class": int(per_class),
        "target_found": int(target_found) if target_found is not None else None,
        "seed": int(seed),
        "classes": ordered_classes,
        "total_tried": total_tried,
        "total_found": total_found,
        "overall_rate": round(overall_rate, 4),
    }
    with (out_dir / "feature_spec.json").open("w", encoding="utf-8") as fh:
        json.dump(spec, fh, indent=2)

    report_df.to_csv(out_dir / "detection_report.csv", index=False)
    print(
        f"Saved alphabet_landmarks.npz {X_arr.shape}, labels.json, "
        f"feature_spec.json, detection_report.csv to {out_dir}"
    )

    return {
        "X": X_arr,
        "y": y_arr,
        "labels": label_to_id,
        "report": report_df,
        "feature_spec": spec,
    }
