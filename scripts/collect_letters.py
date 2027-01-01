"""Interactive webcam recorder for Sanket own-letter landmark samples.

Uses `sanket.alphabet.extract_single_hand_features` (the exact same feature
code path as ASL Alphabet extraction). Frames are processed in raw camera
orientation; only the preview window is mirrored. No images or video are saved.
"""

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

from sanket.alphabet import (
    HAND_CONNECTIONS,
    NORMALIZATION_SPEC,
    extract_single_hand_features,
    make_single_hand_landmarker,
    parse_class_list,
)
from sanket.config import (
    ASL_ALPHABET_TRAIN_DIR,
    DEFAULT_DET_CONFIDENCE,
    HAND_FEATURE_DIM,
    HAND_MODEL_FILE,
    MP_MODELS_DIR,
    OWN_LETTERS_DIR,
    OWN_LETTER_CLASSES,
)
from sanket.recorder import (
    MIN_HANDEDNESS_SCORE_LETTER,
    RecordingSession,
    save_session,
    unique_session_path,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Record own single-hand letter landmarks from webcam (no images saved)."
    )
    parser.add_argument("--signer", required=True, help="Signer name/ID for session files.")
    parser.add_argument(
        "--out",
        type=Path,
        default=OWN_LETTERS_DIR,
        help="Output folder for session .npz files (default: data/own_letters).",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=list(OWN_LETTER_CLASSES),
        help="Classes to record (default: T A R U N S K E 8 IDLE).",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=150,
        help="Target samples per class per session (default: 150).",
    )
    parser.add_argument(
        "--min-interval",
        type=float,
        default=0.1,
        help="Minimum seconds between stored samples (default: 0.1).",
    )
    parser.add_argument(
        "--det",
        type=float,
        default=DEFAULT_DET_CONFIDENCE,
        help="MediaPipe hand detection/presence confidence (default: 0.5).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=MP_MODELS_DIR,
        help="Directory containing hand_landmarker.task (default: mp_models).",
    )
    parser.add_argument(
        "--ref-dir",
        type=Path,
        default=ASL_ALPHABET_TRAIN_DIR,
        help="Folder with reference class subfolders (e.g. asl_alphabet_train) shown beside webcam.",
    )
    parser.add_argument(
        "--no-ref",
        action="store_true",
        help="Hide the reference hand image panel.",
    )
    return parser.parse_args(argv)


def list_reference_images(ref_dir: Path | None, cls: str, *, limit: int = 20) -> list[Path]:
    """Return sorted sample image paths for `cls` from `ref_dir` (empty if missing)."""
    if ref_dir is None:
        return []
    cls_dir = Path(ref_dir) / cls
    if not cls_dir.is_dir():
        return []
    exts = {".jpg", ".jpeg", ".png"}
    imgs = sorted(p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if len(imgs) <= limit:
        return imgs
    # Spread picks evenly across the folder instead of only the first 20 near-duplicate frames.
    idxs = np.linspace(0, len(imgs) - 1, num=limit, dtype=int)
    return [imgs[int(i)] for i in idxs]


def _build_reference_panel(
    ref_img_bgr: np.ndarray | None,
    ref_name: str,
    cls: str,
    panel_h: int,
    panel_w: int = 340,
) -> np.ndarray:
    """Build a dark side panel showing the target letter and its Kaggle reference image."""
    import cv2

    panel = np.full((panel_h, panel_w, 3), (33, 19, 12), dtype=np.uint8)
    cv2.putText(
        panel,
        f"SIGN: {cls}",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (200, 219, 79),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        "Copy this hand shape",
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (218, 198, 192),
        1,
        cv2.LINE_AA,
    )

    box_size = min(panel_w - 40, panel_h - 150)
    x0 = (panel_w - box_size) // 2
    y0 = 86
    if ref_img_bgr is not None:
        resized = cv2.resize(ref_img_bgr, (box_size, box_size), interpolation=cv2.INTER_AREA)
        panel[y0 : y0 + box_size, x0 : x0 + box_size] = resized
        cv2.rectangle(panel, (x0, y0), (x0 + box_size, y0 + box_size), (200, 219, 79), 2)
        cv2.putText(
            panel,
            f"Ref: {ref_name}",
            (20, y0 + box_size + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
    else:
        cv2.rectangle(panel, (x0, y0), (x0 + box_size, y0 + box_size), (80, 80, 90), 2)
        cv2.putText(
            panel,
            "No reference image",
            (x0 + 48, y0 + box_size // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 180, 190),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        panel,
        "r: next sample image",
        (20, panel_h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (95, 185, 255),
        1,
        cv2.LINE_AA,
    )
    return panel


def _draw_mirrored_landmarks(preview: np.ndarray, pts_px: np.ndarray | None) -> None:
    import cv2

    if pts_px is None:
        return
    w = preview.shape[1]
    mirrored = [(int(round((w - 1) - pt[0])), int(round(pt[1]))) for pt in pts_px]
    for a, b in HAND_CONNECTIONS:
        cv2.line(preview, mirrored[a], mirrored[b], (0, 255, 0), 2)
    for i, pt in enumerate(mirrored):
        color = (0, 0, 255) if i == 0 else (255, 255, 0)
        cv2.circle(preview, pt, 4, color, -1)


def _draw_hud(
    preview: np.ndarray,
    session: RecordingSession,
    *,
    hand_present: bool,
    hd_label: str,
    hd_score: float,
    fps: float,
    countdown_remaining: float | None,
    status_msg: str,
) -> None:
    import cv2

    h, w = preview.shape[:2]
    # Dark translucent panel on the left for class counts
    overlay = preview.copy()
    cv2.rectangle(overlay, (0, 0), (210, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, preview, 0.45, 0, preview)

    cv2.putText(
        preview,
        f"CLASS: {session.current_class}",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    mode_color = (0, 0, 255) if session.mode == "recording" else (200, 200, 200)
    if session.mode == "countdown":
        mode_color = (0, 165, 255)
    cv2.putText(
        preview,
        f"MODE: {session.mode.upper()}",
        (10, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        mode_color,
        1,
        cv2.LINE_AA,
    )
    hand_txt = f"HAND: YES ({hd_label} {hd_score:.2f})" if hand_present else "HAND: NO"
    hand_color = (0, 255, 0) if hand_present else (0, 0, 255)
    cv2.putText(
        preview,
        hand_txt,
        (10, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        hand_color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        preview,
        f"FPS: {fps:.1f} | TOTAL: {session.sample_count}",
        (10, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    counts = session.counts_by_class()
    n_classes = len(session.classes)
    if n_classes <= 14:
        y_pos = 126
        for cls in session.classes:
            cnt = counts[cls]
            is_cur = cls == session.current_class
            color = (0, 255, 255) if is_cur else ((0, 255, 0) if cnt >= session.target else (220, 220, 220))
            prefix = "> " if is_cur else "  "
            cv2.putText(
                preview,
                f"{prefix}{cls:<5} {cnt:3d}/{session.target}",
                (10, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )
            y_pos += 20
    else:
        # Compact 2-column layout so all 26 A-Z letters fit cleanly inside 480px height.
        half = (n_classes + 1) // 2
        for idx, cls in enumerate(session.classes):
            col = 0 if idx < half else 1
            row = idx if col == 0 else idx - half
            x_pos = 8 + col * 100
            y_pos = 126 + row * 22
            cnt = counts[cls]
            is_cur = cls == session.current_class
            color = (0, 255, 255) if is_cur else ((0, 255, 0) if cnt >= session.target else (220, 220, 220))
            prefix = ">" if is_cur else " "
            cv2.putText(
                preview,
                f"{prefix}{cls:<2}{cnt:3d}/{session.target}",
                (x_pos, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

    if countdown_remaining is not None:
        digit = str(int(np.ceil(countdown_remaining)))
        cv2.putText(
            preview,
            digit,
            (w // 2 - 20, h // 2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            3.5,
            (0, 165, 255),
            6,
            cv2.LINE_AA,
        )

    if session.mode == "recording":
        cv2.circle(preview, (w - 30, 30), 12, (0, 0, 255), -1)

    if status_msg:
        cv2.putText(
            preview,
            status_msg,
            (220, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        preview,
        "n/p: class | r: next ref | SPACE: rec/stop | u: undo | q: quit & save",
        (10, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def _persist_session(session: RecordingSession, session_path: Path, feature_spec: dict) -> None:
    if session.sample_count == 0:
        return
    arrs = session.to_arrays()
    save_session(session_path, feature_spec=feature_spec, **arrs)
    print(f"Saved {session.sample_count} samples -> {session_path}")


def main(argv: list[str] | None = None) -> int:
    """Run interactive webcam letter recording loop."""
    import cv2

    args = parse_args(argv)
    if args.target <= 0:
        raise ValueError("--target must be >= 1")
    if args.min_interval < 0:
        raise ValueError("--min-interval must be >= 0")

    classes = tuple(parse_class_list(args.classes))
    session = RecordingSession(
        classes=classes,
        signer=args.signer,
        target=args.target,
        min_interval=args.min_interval,
        countdown_seconds=3.0,
    )
    session_path = unique_session_path(args.out, args.signer)
    print(f"Session file (never overwrites prior files): {session_path}")
    print("Classes:", ", ".join(classes))

    mp, hands = make_single_hand_landmarker(det=args.det, pres=args.det, model_dir=args.model_dir)
    feature_spec = {
        "mediapipe_version": str(mp.__version__),
        "api": "tasks (HandLandmarker)",
        "model_file": HAND_MODEL_FILE,
        "num_hands": 1,
        "det_confidence": float(args.det),
        "pres_confidence": float(args.det),
        "feature_dim": HAND_FEATURE_DIM,
        "normalization": NORMALIZATION_SPEC,
        "mirrored_input": False,
        "min_interval": float(args.min_interval),
        "target_per_class": int(args.target),
        "min_handedness_score_letters": MIN_HANDEDNESS_SCORE_LETTER,
    }

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        hands.close()
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    prev_t = time.monotonic()
    fps = 0.0
    status_msg = ""
    status_until = 0.0
    window_name = "Sanket Letter Recorder"
    ref_dir = None if args.no_ref else args.ref_dir
    ref_cache: dict[str, list[Path]] = {
        cls: list_reference_images(ref_dir, cls) for cls in classes
    }
    ref_idx: dict[str, int] = {cls: 0 for cls in classes}
    ref_img_cache: dict[Path, np.ndarray | None] = {}

    def _get_ref_panel(cls: str, panel_h: int) -> np.ndarray | None:
        if ref_dir is None:
            return None
        paths = ref_cache.get(cls, [])
        if not paths:
            return _build_reference_panel(None, "", cls, panel_h)
        p = paths[ref_idx[cls] % len(paths)]
        if p not in ref_img_cache:
            ref_img_cache[p] = cv2.imread(str(p))
        return _build_reference_panel(ref_img_cache[p], p.name, cls, panel_h)

    try:
        while True:
            ok, bgr_raw = cap.read()
            if not ok:
                print("Camera read failed; stopping.")
                break

            now = time.monotonic()
            dt = now - prev_t
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            prev_t = now

            # Process raw (non-mirrored) frame using the shared single-hand feature path.
            rgb_raw = cv2.cvtColor(bgr_raw, cv2.COLOR_BGR2RGB)
            feat, pts_px, hd_label, hd_score, raw = extract_single_hand_features(
                rgb_raw,
                hands,
                mp=mp,
                return_raw=True,
            )

            recorded, burst_completed = session.maybe_record(
                feat,
                hd_label,
                hd_score,
                mono_now=now,
                wall_timestamp=time.time(),
                raw=raw,
            )
            if burst_completed:
                _persist_session(session, session_path, feature_spec)
                status_msg = f"Target reached for {session.current_class}! Saved."
                status_until = now + 2.5

            countdown_rem = session.update_countdown(now)

            # Mirror ONLY the preview and drawn landmarks.
            preview = cv2.flip(bgr_raw, 1)
            _draw_mirrored_landmarks(preview, pts_px)
            active_msg = status_msg if now < status_until else ""
            _draw_hud(
                preview,
                session,
                hand_present=(feat is not None),
                hd_label=hd_label,
                hd_score=hd_score,
                fps=fps,
                countdown_remaining=countdown_rem,
                status_msg=active_msg,
            )
            ref_panel = _get_ref_panel(session.current_class, preview.shape[0])
            display = np.hstack([preview, ref_panel]) if ref_panel is not None else preview
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                session.stop_burst()
                _persist_session(session, session_path, feature_spec)
                break
            elif key == ord("n"):
                if session.stop_burst():
                    _persist_session(session, session_path, feature_spec)
                session.next_class()
            elif key == ord("p"):
                if session.stop_burst():
                    _persist_session(session, session_path, feature_spec)
                session.prev_class()
            elif key == ord("r"):
                cur = session.current_class
                if ref_cache.get(cur):
                    ref_idx[cur] = (ref_idx[cur] + 1) % len(ref_cache[cur])
            elif key == ord(" "):
                prev_mode = session.mode
                new_mode = session.toggle_recording(now)
                if prev_mode == "recording" and new_mode == "idle":
                    _persist_session(session, session_path, feature_spec)
                    status_msg = "Burst saved."
                    status_until = now + 2.0
                elif prev_mode == "idle" and new_mode == "idle":
                    status_msg = f"{session.current_class} already at target."
                    status_until = now + 2.0
            elif key == ord("u"):
                removed = session.undo_last_burst()
                if removed > 0:
                    _persist_session(session, session_path, feature_spec)
                    status_msg = f"Undid {removed} samples."
                else:
                    status_msg = "Nothing to undo."
                status_until = now + 2.0
    finally:
        cap.release()
        cv2.destroyAllWindows()
        hands.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
