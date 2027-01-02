"""Train and evaluate the single-hand letter classifier (A-Z, 8, IDLE).

Runs three experiments: (A) dataset only, (B) own only, (C) dataset + own.
Training code does not import MediaPipe or OpenCV.
"""

import argparse
import glob
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from sanket.config import (
    DATA_DIR,
    LOCKED_TEST_LIST_PATH,
    OWN_LETTERS_DIR,
    OWN_LETTER_CLASSES,
    PROJECT_ROOT,
)
from sanket.letter_features import BASE_VARIANTS
from sanket.letters import (
    LetterClassifier,
    build_union_labels,
    check_no_locked_in_training,
    load_alphabet_dataset,
    load_locked_test_names,
    load_own_sessions,
    mirror_features,
    repeat_samples,
    split_own_by_time,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate A-Z + 8 + IDLE single-hand letter classifiers."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATA_DIR / "alphabet_data" / "alphabet_landmarks.npz",
        help="Path to public alphabet_landmarks.npz.",
    )
    parser.add_argument(
        "--own-train",
        nargs="+",
        default=[str(DATA_DIR / "own_letters" / "*.npz")],
        help="Glob pattern(s) or paths for own-letter training session .npz files.",
    )
    parser.add_argument(
        "--own-test",
        nargs="+",
        default=None,
        help="Optional glob pattern(s) or paths for held-out own-letter test session .npz files.",
    )
    parser.add_argument(
        "--model",
        choices=("knn", "knn5", "knn15", "svm", "mlp"),
        default="knn",
        help="Classifier family when not running locked-test comparison (default: knn).",
    )
    parser.add_argument(
        "--locked-list",
        type=Path,
        default=LOCKED_TEST_LIST_PATH,
        help="File listing locked test session filenames (default: configs/locked_test.txt).",
    )
    parser.add_argument(
        "--hard-sessions",
        nargs="+",
        default=None,
        help="Optional glob(s) or paths of hard-example sessions saved by live_eval_letters.py.",
    )
    parser.add_argument(
        "--hard-repeat",
        type=int,
        default=2,
        help="Repeat hard-example training sessions R times (default: 2).",
    )
    parser.add_argument(
        "--feature",
        choices=BASE_VARIANTS,
        default="xyz63",
        help="Feature variant computed from base 63-d landmarks (default: xyz63).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Optional closed class list, space- or comma-separated (default: all union classes).",
    )
    parser.add_argument(
        "--own-only",
        action="store_true",
        help="Train/evaluate only experiment B (own sessions only), skipping public dataset.",
    )
    parser.add_argument(
        "--dataset-only",
        action="store_true",
        help="Train/evaluate only experiment A (public dataset only, no own sessions needed).",
    )
    parser.add_argument(
        "--mirror-aug",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Add mirrored copies to training sets only (default: on).",
    )
    parser.add_argument(
        "--own-repeat",
        type=int,
        default=3,
        help="Repeat own training samples R times (default: 3).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "models" / "letters" / "run",
        help="Output folder for best model and metrics.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed (default: 0).")
    parser.add_argument(
        "--max-dataset-per-class",
        type=int,
        default=None,
        help="Optional cap per class in public dataset (for fast smoke tests).",
    )
    return parser.parse_args(argv)


def _parse_classes(raw: list[str] | None) -> list[str] | None:
    if raw is None:
        return None
    import string

    items: list[str] = []
    for entry in raw:
        for part in str(entry).split(","):
            p = part.strip()
            if not p:
                continue
            if p.upper() == "A-Z":
                items.extend(string.ascii_uppercase)
            else:
                items.append(p)
    return items or None


def _filter_to_classes(
    X: np.ndarray,
    y_raw: np.ndarray,
    raw_class_names: list[str],
    label_to_id: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    keep_idx: list[int] = []
    mapped_y: list[int] = []
    for i, cls_idx in enumerate(y_raw.tolist()):
        name = raw_class_names[cls_idx]
        if name in label_to_id:
            keep_idx.append(i)
            mapped_y.append(label_to_id[name])
    if not keep_idx:
        return (
            np.zeros((0, X.shape[1]), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    return X[np.array(keep_idx, dtype=np.int64)], np.array(mapped_y, dtype=np.int64)


def _is_glob_pattern(pat: str) -> bool:
    return any(ch in pat for ch in ("*", "?", "["))


def _expand_train_globs_excluding_locked(
    patterns: list[str],
    locked_names: list[str],
    *,
    label: str,
) -> list[Path]:
    locked_set = {Path(n).name for n in locked_names}
    found: set[Path] = set()
    excluded: set[str] = set()
    for pat in patterns:
        if _is_glob_pattern(pat):
            for m in glob.glob(pat):
                p = Path(m).resolve()
                if p.name in locked_set:
                    excluded.add(p.name)
                else:
                    found.add(p)
        else:
            p = Path(pat).resolve()
            if p.name in locked_set:
                raise ValueError(
                    f"Refusing locked test session in {label}: {p.name}"
                )
            if p.exists():
                found.add(p)
    if excluded:
        print(f"Auto-excluded locked test session(s) from {label}: {sorted(excluded)}")
    result = sorted(found)
    check_no_locked_in_training(result, locked_names)
    return result


def _resolve_locked_paths(locked_names: list[str], own_dir: Path = OWN_LETTERS_DIR) -> list[Path]:
    paths: list[Path] = []
    for name in locked_names:
        candidate = Path(name)
        if candidate.exists():
            paths.append(candidate.resolve())
        else:
            alt = own_dir / Path(name).name
            if alt.exists():
                paths.append(alt.resolve())
            else:
                print(f"WARNING: Locked test session listed but not found on disk: {name}")
    return sorted(set(paths))


def _conf_correct_wrong(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confs: np.ndarray,
) -> tuple[float, float]:
    correct = y_pred == y_true
    mc = float(confs[correct].mean()) if correct.any() else float("nan")
    mw = float(confs[~correct].mean()) if (~correct).any() else float("nan")
    return mc, mw


def _expand_globs(patterns: list[str]) -> list[Path]:
    found: set[Path] = set()
    for pat in patterns:
        matches = glob.glob(pat)
        if matches:
            found.update(Path(m).resolve() for m in matches)
        else:
            p = Path(pat)
            if p.exists():
                found.add(p.resolve())
    return sorted(found)


def _cap_per_class(
    X: np.ndarray,
    y: np.ndarray,
    max_per_class: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    keep: list[int] = []
    for cls_id in np.unique(y):
        idx = np.flatnonzero(y == cls_id)
        if idx.size > max_per_class:
            idx = rng.choice(idx, size=max_per_class, replace=False)
        keep.extend(idx.tolist())
    keep_arr = np.sort(np.array(keep, dtype=np.int64))
    return X[keep_arr], y[keep_arr]


def _top_confusions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id_to_label: dict[int, str],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str]] = Counter()
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        if t != p:
            counts[(id_to_label[t], id_to_label[p])] += 1
    return [
        {"true": src, "pred": dst, "count": int(cnt)}
        for (src, dst), cnt in counts.most_common(top_k)
    ]


def _evaluate_split(
    clf: LetterClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
    id_to_label: dict[int, str],
    demo_ids: set[int],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    y_pred, _confs = clf.predict_batch(X_test)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mean_ms = elapsed_ms / max(1, len(y_test))

    overall_acc = float((y_pred == y_test).mean()) if len(y_test) else 0.0
    demo_mask = np.isin(y_test, list(demo_ids))
    demo_acc = float((y_pred[demo_mask] == y_test[demo_mask]).mean()) if demo_mask.any() else float("nan")

    present_ids = sorted(set(y_test.tolist()) | set(y_pred.tolist()))
    present_names = [id_to_label[i] for i in present_ids]
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=present_ids,
        target_names=present_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_test,
        y_pred,
        labels=present_ids,
        target_names=present_names,
        zero_division=0,
    )
    confusions = _top_confusions(y_test, y_pred, id_to_label, top_k=10)
    return {
        "n_samples": int(len(y_test)),
        "overall_acc": overall_acc,
        "demo_acc": demo_acc,
        "mean_pred_ms": mean_ms,
        "report_dict": report_dict,
        "report_text": report_text,
        "top_confusions": confusions,
        "y_pred": y_pred,
    }


def _apply_mirror_aug(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    mirror_aug: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if not mirror_aug:
        return X_tr, y_tr
    return (
        np.concatenate([X_tr, mirror_features(X_tr)], axis=0),
        np.concatenate([y_tr, y_tr], axis=0),
    )


def main(argv: list[str] | None = None) -> int:
    """Run experiments (A) dataset only, (B) own only, and (C) dataset + own."""
    args = parse_args(argv)
    if args.own_repeat < 1:
        raise ValueError("--own-repeat must be >= 1")
    if args.hard_repeat < 1:
        raise ValueError("--hard-repeat must be >= 1")

    if args.own_only and args.dataset_only:
        raise ValueError("Cannot pass both --own-only and --dataset-only.")

    locked_names = load_locked_test_names(args.locked_list)
    if args.dataset_only:
        own_train_files = []
        hard_files = []
        explicit_test_files = []
        locked_paths = []
        own_test_files = []
    else:
        own_train_files = _expand_train_globs_excluding_locked(
            args.own_train, locked_names, label="--own-train"
        )
        if not own_train_files:
            raise FileNotFoundError(f"No training session files matched --own-train: {args.own_train}")

        hard_files = []
        if args.hard_sessions:
            hard_files = _expand_train_globs_excluding_locked(
                args.hard_sessions, locked_names, label="--hard-sessions"
            )
            print(f"Hard-example sessions ({len(hard_files)}, repeat={args.hard_repeat}): {[p.name for p in hard_files]}")

        explicit_test_files = _expand_globs(args.own_test) if args.own_test else []
        if args.own_test and not explicit_test_files:
            raise FileNotFoundError(f"No session files matched --own-test: {args.own_test}")
        locked_paths = _resolve_locked_paths(locked_names)
        own_test_files = sorted(set(explicit_test_files) | set(locked_paths))
        overlap = set(own_train_files + hard_files) & set(own_test_files)
        if overlap:
            raise ValueError(f"Files appear in both training and test: {sorted(overlap)}")

    # Build label map (closed --classes if given, otherwise union of all classes)
    requested_classes = _parse_classes(args.classes)
    own_tr_meta = load_own_sessions(own_train_files + hard_files) if (own_train_files or hard_files) else {"class_names": []}
    own_te_meta = load_own_sessions(own_test_files) if own_test_files else {"class_names": []}
    if args.own_only:
        ds_meta: dict[str, Any] = {"class_names": [], "feature_spec": {}}
    else:
        ds_meta = load_alphabet_dataset(args.dataset)

    if requested_classes is not None:
        label_to_id = {name: idx for idx, name in enumerate(sorted(set(requested_classes)))}
    else:
        label_to_id = build_union_labels(
            ds_meta["class_names"],
            own_tr_meta["class_names"],
            own_te_meta["class_names"],
        )
    id_to_label = {v: k for k, v in label_to_id.items()}
    demo_ids = {label_to_id[c] for c in OWN_LETTER_CLASSES if c in label_to_id}
    print(
        f"Label set: {len(label_to_id)} classes | feature={args.feature} | "
        f"model={args.model} | mirror_aug={args.mirror_aug} | "
        f"own_only={args.own_only} | own_repeat={args.own_repeat} | seed={args.seed}"
    )

    # Load and filter public dataset (unless --own-only)
    ds_spec: dict[str, Any] = {}
    X_ds_tr = np.zeros((0, 63), dtype=np.float32)
    y_ds_tr = np.zeros((0,), dtype=np.int64)
    X_ds_te = np.zeros((0, 63), dtype=np.float32)
    y_ds_te = np.zeros((0,), dtype=np.int64)
    if not args.own_only:
        ds = load_alphabet_dataset(args.dataset)
        ds_spec = ds.get("feature_spec", {})
        X_ds, y_ds = _filter_to_classes(ds["X"], ds["y"], ds["class_names"], label_to_id)
        if args.max_dataset_per_class is not None:
            X_ds, y_ds = _cap_per_class(X_ds, y_ds, args.max_dataset_per_class, seed=args.seed)
            print(f"Capped dataset to <= {args.max_dataset_per_class} per class ({len(y_ds)} total)")
        if len(y_ds) > 0:
            X_ds_tr, X_ds_te, y_ds_tr, y_ds_te = train_test_split(
                X_ds, y_ds, test_size=0.2, stratify=y_ds, random_state=args.seed
            )
            print(
                "WARNING: Dataset test split (80/20 stratified) is OPTIMISTIC "
                "(single signer, plain background, near-duplicate images)."
            )

    # Load and filter own sessions (respecting each file's own class_names)
    def _load_filtered_own(paths: list[Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        from sanket.recorder import load_session

        Xs, ys, tss, specs = [], [], [], []
        for p in sorted(paths):
            sess = load_session(p)
            if sess["X"].shape[0] == 0:
                continue
            xf, yf = _filter_to_classes(sess["X"], sess["y"], [str(c) for c in sess["class_names"]], label_to_id)
            if len(yf) == 0:
                continue
            Xs.append(xf)
            ys.append(yf)
            tss.append(np.asarray(sess["timestamps"], dtype=np.float64)[
                np.isin([str(sess["class_names"][i]) for i in sess["y"].tolist()], list(label_to_id.keys()))
            ])
            specs.append(sess["feature_spec"])
        if not Xs:
            return (
                np.zeros((0, 63), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.float64),
                specs,
            )
        return np.concatenate(Xs, axis=0), np.concatenate(ys, axis=0), np.concatenate(tss, axis=0), specs

    if args.dataset_only:
        if len(y_ds_tr) == 0:
            raise ValueError(f"No samples found in dataset {args.dataset} for classes {sorted(label_to_id)}")
        X_tr, y_tr = _apply_mirror_aug(X_ds_tr, y_ds_tr, args.mirror_aug)
        clf = LetterClassifier(
            model_type=args.model,
            feature_variant=args.feature,
            seed=args.seed,
            labels=label_to_id,
        )
        clf.fit(X_tr, y_tr)
        ev_raw = _evaluate_split(clf, X_ds_te, y_ds_te, id_to_label, demo_ids)
        ev_mir = _evaluate_split(clf, mirror_features(X_ds_te), y_ds_te, id_to_label, demo_ids)
        print(
            f"\n=== A_dataset_only — ds_raw (acc={ev_raw['overall_acc']:.4f}, "
            f"ms/sample={ev_raw['mean_pred_ms']:.4f}) ==="
        )
        print(f"ds_mirrored acc={ev_mir['overall_acc']:.4f}")
        print(ev_raw["report_text"])
        print("Top 10 confusions (true -> predicted):")
        if ev_raw["top_confusions"]:
            for c in ev_raw["top_confusions"]:
                print(f"  {c['true']} -> {c['pred']}: {c['count']}")
        else:
            print("  (none)")
        feature_spec_ds: dict[str, Any] = {
            "feature_dim": 63,
            "feature_variant": args.feature,
            "normalization": ds_spec.get("normalization", ""),
            "mediapipe_version": ds_spec.get("mediapipe_version", ""),
            "dataset_det_confidence": ds_spec.get("det_confidence"),
            "dataset_pres_confidence": ds_spec.get("pres_confidence"),
            "mirror_aug": bool(args.mirror_aug),
            "model_type": args.model,
            "dataset_only": True,
            "seed": int(args.seed),
            "classes": sorted(label_to_id.keys()),
            "best_experiment": "A_dataset_only",
            "demo_classes": list(OWN_LETTER_CLASSES),
        }
        clf.save(args.out, labels=label_to_id, feature_spec=feature_spec_ds)
        cm_ids = sorted(set(y_ds_te.tolist()) | set(ev_raw["y_pred"].tolist()))
        cm_names = [id_to_label[i] for i in cm_ids]
        pd.DataFrame(
            confusion_matrix(y_ds_te, ev_raw["y_pred"], labels=cm_ids),
            index=cm_names,
            columns=cm_names,
        ).to_csv(args.out / "confusion_matrix.csv")
        with (args.out / "metrics.json").open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "best_experiment": "A_dataset_only",
                    "model_type": args.model,
                    "feature_variant": args.feature,
                    "mirror_aug": bool(args.mirror_aug),
                    "seed": int(args.seed),
                    "optimistic_warnings": {
                        "dataset_split": "single signer, plain background, near-duplicate images",
                    },
                    "ds_raw": {k: v for k, v in ev_raw.items() if k not in ("y_pred", "report_text")},
                    "ds_mirrored": {k: v for k, v in ev_mir.items() if k not in ("y_pred", "report_text")},
                },
                fh,
                indent=2,
            )
        print(f"Saved dataset-only model & reports to {args.out}")
        return 0

    X_own_all, y_own_all, ts_own_all, own_specs = _load_filtered_own(own_train_files)
    X_hard_raw, y_hard_raw, _ts_hard, _hard_specs = (
        _load_filtered_own(hard_files)
        if hard_files
        else (
            np.zeros((0, 63), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float64),
            [],
        )
    )
    if len(y_hard_raw) > 0:
        X_hard_rep, y_hard_rep = repeat_samples(X_hard_raw, y_hard_raw, args.hard_repeat)
        print(
            f"Hard examples: {len(y_hard_raw)} raw x {args.hard_repeat} "
            f"= {len(y_hard_rep)} added to training"
        )
    else:
        X_hard_rep, y_hard_rep = X_hard_raw, y_hard_raw

    if own_test_files:
        X_own_te, y_own_te, _ts_te, _te_specs = _load_filtered_own(own_test_files)
        X_own_tr, y_own_tr = X_own_all, y_own_all
        own_split_mode = "locked_or_separate_sessions"
        print(
            f"Own split: {len(own_train_files)} train session(s) ({len(y_own_tr)} samples), "
            f"{len(own_test_files)} test session(s) ({len(y_own_te)} samples)."
        )
        # Warn if locked test has fewer than 100 frames per letter
        if locked_paths:
            low_classes = [
                f"{id_to_label[cid]}={int((y_own_te == cid).sum())}"
                for cid in sorted(label_to_id.values())
                if int((y_own_te == cid).sum()) < 100
            ]
            if low_classes:
                print(f"WARNING: Locked test has < 100 frames for: {', '.join(low_classes)}")
    else:
        X_own_tr, y_own_tr, X_own_te, y_own_te = split_own_by_time(
            X_own_all, y_own_all, ts_own_all, train_frac=0.7
        )
        own_split_mode = "time_70_30_same_sessions"
        print(
            "WARNING: No --own-test or locked test given; splitting each class by time order "
            "(first 70% train, last 30% test). This result is OPTIMISTIC because "
            "the same session, lighting, and signer appear in train and test."
        )
        print(f"Own split (time order): train={len(y_own_tr)}, test={len(y_own_te)}.")

    # Combine own training data with repeated hard examples (training side only).
    if len(y_hard_rep) > 0:
        X_own_tr = np.concatenate([X_own_tr, X_hard_rep], axis=0)
        y_own_tr = np.concatenate([y_own_tr, y_hard_rep], axis=0)

    # Prepare training sets
    X_own_tr_rep, y_own_tr_rep = repeat_samples(X_own_tr, y_own_tr, args.own_repeat)

    # If locked test sessions exist, run the 4-model comparison (knn5, knn15, svm, mlp).
    if locked_paths and len(y_own_te) > 0:
        if args.own_only:
            X_tr_cmp, y_tr_cmp = _apply_mirror_aug(X_own_tr, y_own_tr, args.mirror_aug)
        else:
            X_tr_cmp, y_tr_cmp = _apply_mirror_aug(
                np.concatenate([X_ds_tr, X_own_tr_rep], axis=0),
                np.concatenate([y_ds_tr, y_own_tr_rep], axis=0),
                args.mirror_aug,
            )

        cmp_models = ("knn5", "knn15", "svm", "mlp")
        cmp_rows: list[dict[str, Any]] = []
        cmp_clfs: dict[str, LetterClassifier] = {}
        cmp_evals: dict[str, dict[str, Any]] = {}
        for m_name in cmp_models:
            clf = LetterClassifier(
                model_type=m_name,
                feature_variant=args.feature,
                seed=args.seed,
                labels=label_to_id,
            )
            clf.fit(X_tr_cmp, y_tr_cmp)
            t0 = time.perf_counter()
            preds, confs = clf.predict_batch(X_own_te)
            ms_per = ((time.perf_counter() - t0) * 1000.0) / max(1, len(y_own_te))
            overall_acc = float((preds == y_own_te).mean())
            demo_mask = np.isin(y_own_te, list(demo_ids))
            demo_acc = float((preds[demo_mask] == y_own_te[demo_mask]).mean()) if demo_mask.any() else float("nan")
            present_ids = sorted(set(y_own_te.tolist()) | set(preds.tolist()))
            present_names = [id_to_label[i] for i in present_ids]
            rep_dict = classification_report(
                y_own_te, preds, labels=present_ids, target_names=present_names,
                output_dict=True, zero_division=0,
            )
            t_f1 = float(rep_dict.get("T", {}).get("f1-score", float("nan")))
            s_f1 = float(rep_dict.get("S", {}).get("f1-score", float("nan")))
            conf_c, conf_w = _conf_correct_wrong(y_own_te, preds, confs)
            cmp_rows.append(
                {
                    "model": m_name,
                    "overall_acc": round(overall_acc, 4),
                    "demo_acc": round(demo_acc, 4),
                    "T_f1": round(t_f1, 4) if not np.isnan(t_f1) else None,
                    "S_f1": round(s_f1, 4) if not np.isnan(s_f1) else None,
                    "conf_correct": round(conf_c, 4) if not np.isnan(conf_c) else None,
                    "conf_wrong": round(conf_w, 4) if not np.isnan(conf_w) else None,
                    "ms_per_sample": round(ms_per, 4),
                }
            )
            cmp_clfs[m_name] = clf
            cmp_evals[m_name] = {
                "overall_acc": overall_acc,
                "demo_acc": demo_acc,
                "preds": preds,
                "report_dict": rep_dict,
                "report_text": classification_report(
                    y_own_te, preds, labels=present_ids, target_names=present_names, zero_division=0
                ),
                "top_confusions": _top_confusions(y_own_te, preds, id_to_label, top_k=10),
                "conf_correct": conf_c,
                "conf_wrong": conf_w,
                "ms_per_sample": ms_per,
            }

        print("\n=== Locked Test Model Comparison ===")
        print(pd.DataFrame(cmp_rows).to_string(index=False))

        best_model_name = max(
            cmp_models,
            key=lambda m: (cmp_evals[m]["demo_acc"], cmp_evals[m]["overall_acc"]),
        )
        best_ev = cmp_evals[best_model_name]
        best_clf = cmp_clfs[best_model_name]
        print(
            f"\nBest model on locked test (by demo_acc): {best_model_name} "
            f"(demo_acc={best_ev['demo_acc']:.4f}, overall_acc={best_ev['overall_acc']:.4f})"
        )
        print(best_ev["report_text"])
        print("Top 10 confusions (true -> predicted):")
        for c in best_ev["top_confusions"]:
            print(f"  {c['true']} -> {c['pred']}: {c['count']}")

        own_spec = own_specs[0] if own_specs else {}
        feature_spec = {
            "feature_dim": 63,
            "feature_variant": args.feature,
            "normalization": ds_spec.get("normalization") or own_spec.get("normalization", ""),
            "mediapipe_version": ds_spec.get("mediapipe_version") or own_spec.get("mediapipe_version", ""),
            "mirror_aug": bool(args.mirror_aug),
            "model_type": best_model_name,
            "own_only": bool(args.own_only),
            "own_repeat": int(args.own_repeat),
            "hard_repeat": int(args.hard_repeat),
            "hard_sessions": [p.name for p in hard_files],
            "locked_test_sessions": [p.name for p in locked_paths],
            "seed": int(args.seed),
            "classes": sorted(label_to_id.keys()),
            "demo_classes": list(OWN_LETTER_CLASSES),
        }
        best_clf.save(args.out, labels=label_to_id, feature_spec=feature_spec)
        cm_ids = sorted(set(y_own_te.tolist()) | set(best_ev["preds"].tolist()))
        cm_names = [id_to_label[i] for i in cm_ids]
        pd.DataFrame(
            confusion_matrix(y_own_te, best_ev["preds"], labels=cm_ids),
            index=cm_names,
            columns=cm_names,
        ).to_csv(args.out / "confusion_matrix.csv")
        with (args.out / "metrics.json").open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "best_model": best_model_name,
                    "locked_test_sessions": [p.name for p in locked_paths],
                    "comparison": cmp_rows,
                    "best_report": best_ev["report_dict"],
                    "best_top_confusions": best_ev["top_confusions"],
                },
                fh,
                indent=2,
            )
        print(f"Saved best model ({best_model_name}) & reports to {args.out}")
        return 0

    if args.own_only:
        experiments = {
            "B_own_only": _apply_mirror_aug(X_own_tr, y_own_tr, args.mirror_aug),
        }
    else:
        experiments = {
            "A_dataset_only": _apply_mirror_aug(X_ds_tr, y_ds_tr, args.mirror_aug),
            "B_own_only": _apply_mirror_aug(X_own_tr_rep, y_own_tr_rep, args.mirror_aug),
            "C_dataset_plus_own": _apply_mirror_aug(
                np.concatenate([X_ds_tr, X_own_tr_rep], axis=0),
                np.concatenate([y_ds_tr, y_own_tr_rep], axis=0),
                args.mirror_aug,
            ),
        }

    trained_models: dict[str, LetterClassifier] = {}
    results: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []

    for exp_name, (X_tr, y_tr) in experiments.items():
        clf = LetterClassifier(
            model_type=args.model,
            feature_variant=args.feature,
            seed=args.seed,
            labels=label_to_id,
        )
        clf.fit(X_tr, y_tr)
        trained_models[exp_name] = clf

        evals: dict[str, dict[str, Any]] = {
            "own_raw": _evaluate_split(clf, X_own_te, y_own_te, id_to_label, demo_ids),
            "own_mirrored": _evaluate_split(
                clf, mirror_features(X_own_te), y_own_te, id_to_label, demo_ids
            ),
        }
        if exp_name in ("A_dataset_only", "C_dataset_plus_own") and len(y_ds_te) > 0:
            evals["ds_raw"] = _evaluate_split(clf, X_ds_te, y_ds_te, id_to_label, demo_ids)
            evals["ds_mirrored"] = _evaluate_split(
                clf, mirror_features(X_ds_te), y_ds_te, id_to_label, demo_ids
            )

        results[exp_name] = evals
        for split_name, ev in evals.items():
            summary_rows.append(
                {
                    "experiment": exp_name,
                    "eval_set": split_name,
                    "n": ev["n_samples"],
                    "overall_acc": round(ev["overall_acc"], 4),
                    "demo_acc": round(ev["demo_acc"], 4) if not np.isnan(ev["demo_acc"]) else None,
                    "ms_per_sample": round(ev["mean_pred_ms"], 4),
                }
            )

    print("\n=== Summary Table ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))

    # Print detailed reports and top confusions
    for exp_name, evals in results.items():
        ev = evals["own_raw"]
        print(f"\n=== {exp_name} — own_raw (acc={ev['overall_acc']:.4f}, ms/sample={ev['mean_pred_ms']:.4f}) ===")
        print(ev["report_text"])
        print("Top 10 confusions (true -> predicted):")
        if ev["top_confusions"]:
            for c in ev["top_confusions"]:
                print(f"  {c['true']} -> {c['pred']}: {c['count']}")
        else:
            print("  (none)")

    # Select best experiment by own_raw accuracy (tie-break: own_mirrored, then C > B > A)
    rank_order = {"A_dataset_only": 0, "B_own_only": 1, "C_dataset_plus_own": 2}
    best_name = max(
        results.keys(),
        key=lambda k: (
            results[k]["own_raw"]["overall_acc"],
            results[k]["own_mirrored"]["overall_acc"],
            rank_order[k],
        ),
    )
    best_clf = trained_models[best_name]
    print(
        f"\nBest experiment (by own-test accuracy): {best_name} "
        f"(own_raw={results[best_name]['own_raw']['overall_acc']:.4f}, "
        f"own_mirrored={results[best_name]['own_mirrored']['overall_acc']:.4f})"
    )

    own_spec = own_specs[0] if own_specs else {}
    feature_spec: dict[str, Any] = {
        "feature_dim": 63,
        "feature_variant": args.feature,
        "normalization": ds_spec.get("normalization") or own_spec.get("normalization", ""),
        "mediapipe_version": ds_spec.get("mediapipe_version") or own_spec.get("mediapipe_version", ""),
        "dataset_det_confidence": ds_spec.get("det_confidence"),
        "dataset_pres_confidence": ds_spec.get("pres_confidence"),
        "own_det_confidence": own_spec.get("det_confidence"),
        "own_pres_confidence": own_spec.get("pres_confidence"),
        "mirror_aug": bool(args.mirror_aug),
        "model_type": args.model,
        "own_only": bool(args.own_only),
        "own_repeat": int(args.own_repeat),
        "seed": int(args.seed),
        "classes": sorted(label_to_id.keys()),
        "best_experiment": best_name,
        "own_split_mode": own_split_mode,
        "demo_classes": list(OWN_LETTER_CLASSES),
    }

    best_clf.save(args.out, labels=label_to_id, feature_spec=feature_spec)

    # Save confusion matrix CSV for best model on own_raw test set
    best_pred = results[best_name]["own_raw"]["y_pred"]
    cm_ids = sorted(set(y_own_te.tolist()) | set(best_pred.tolist()))
    cm_names = [id_to_label[i] for i in cm_ids]
    cm = confusion_matrix(y_own_te, best_pred, labels=cm_ids)
    pd.DataFrame(cm, index=cm_names, columns=cm_names).to_csv(args.out / "confusion_matrix.csv")

    serializable_results: dict[str, Any] = {}
    for exp_name, evals in results.items():
        serializable_results[exp_name] = {
            split_name: {
                k: v for k, v in ev.items() if k not in ("y_pred", "report_text")
            }
            for split_name, ev in evals.items()
        }

    metrics = {
        "best_experiment": best_name,
        "model_type": args.model,
        "mirror_aug": bool(args.mirror_aug),
        "own_repeat": int(args.own_repeat),
        "seed": int(args.seed),
        "own_split_mode": own_split_mode,
        "optimistic_warnings": {
            "dataset_split": "single signer, plain background, near-duplicate images",
            "own_split": (
                "none (separate session files)"
                if own_test_files
                else "same session, lighting, and signer (70/30 time split)"
            ),
        },
        "experiments": serializable_results,
    }
    with (args.out / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print(
        f"Saved model.joblib, labels.json, feature_spec.json, metrics.json, "
        f"confusion_matrix.csv to {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
