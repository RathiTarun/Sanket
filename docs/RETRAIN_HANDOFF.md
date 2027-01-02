# Sanket — Full A–Z Retrain Handoff (for Supercomputer Training)

Short summary of recent repo/data changes and the exact dataset format, so another agent can design and run supercomputer training that plugs straight back into the local webcam app.

## 1. Environment & Cluster Constraints
- **Laptop (inference & webcam):** Windows, Python 3.12, `mediapipe==0.10.35` (Tasks API only), Streamlit app (`app\main.py`) + OpenCV CLI (`scripts\live_letters.py`).
- **Cluster (training only):** Slurm, `partition=gpu`, 12 h max per job, 4 jobs max at once, 20 GB storage, internet available inside jobs.
- **No MediaPipe or OpenCV on cluster:** `pyproject.toml` has `dependencies = []`. Install on cluster with:
  ```bash
  pip install --no-cache-dir -r requirements-train.txt
  pip install -e . --no-deps
  ```
- **Existing cluster docs/jobs:** `docs/cluster.md`, `jobs/smoke_test.sbatch`, `jobs/train.sbatch` (word GRU reference).

## 2. Recent Changes Made
- **Archived old letter models & data** (nothing deleted; word model `models/words_seed0/`, `data/sanket_data/`, and raw Kaggle images `data/asl_alphabet/` were left untouched):
  - `models/letters/` -> `archive/20270101_pre_retrain/models_letters/`
  - `data/alphabet_data/` -> `archive/20270101_pre_retrain/alphabet_data/`
  - `data/own_letters/` -> `archive/20270101_pre_retrain/own_letters/`
- **Git-ignore & locked test:**
  - `.gitignore`: added `archive/`.
  - `configs/locked_test.txt`: commented out archived file `ATHARVA_20261230_094605.npz`.
- **Code changes** (latest commits: `789e72f`, `37109a4`; `scripts/train_letters.py` currently has uncommitted edits):
  - `src/sanket/alphabet.py`: added `--classes A-Z` range expansion in `parse_class_list()`, plus per-class progress & ETA logging in `extract_alphabet()`.
  - `scripts/extract_alphabet.py`: set `GLOG_minloglevel=2` and `TF_CPP_MIN_LOG_LEVEL=2` before importing MediaPipe.
  - `scripts/collect_letters.py`: added `--ref-dir` (default `asl_alphabet_train`) side-by-side Kaggle reference photo panel (`r` cycles 20 evenly spaced images), `--no-ref`, and a 2-column HUD so all 26 A–Z classes fit on screen.
  - `scripts/train_letters.py` *(uncommitted)*: added `--dataset-only` (train/eval on public dataset with no own webcam sessions required) and `A-Z` range expansion in `_parse_classes()` (still zero `mediapipe`/`cv2` imports).
  - Earlier M2 fix (`86a38e3`, `789e72f`): `src/sanket/engine/camera.py` now includes `LocalMjpegServer` (`127.0.0.1` loopback MJPEG stream) for smooth live camera feed inside Streamlit.

## 3. Extracted Full A–Z Dataset (Ready to Upload)
All **78,000** Kaggle ASL Alphabet images (`A–Z`, 3,000 per class; `del`, `nothing`, `space` skipped) were extracted locally with `mediapipe==0.10.35`, `det=0.5`, `pres=0.5`, `upscale=1.0`, `seed=0`, `--store-raw`:
- **Detection rate:** **60,282 / 78,000 (77.3%)** hands found (`Left=2,855`, `Right=57,427`, `Other=0`).
- **Weakest classes:** `N` 42.5% (1,275), `M` 53.4% (1,603), `C` 65.4% (1,962), `P` 68.0% (2,040).
- **Strongest classes:** `F` 95.5% (2,864), `K` 90.0% (2,699), `Y` 86.0% (2,580), `J` 85.7% (2,571).

Files inside `data/alphabet_data/` (**~40 MB total**, git-ignored — upload manually):
1. `alphabet_landmarks.npz` (`13.1 MB`, `allow_pickle=False`):
   - `X`: `(60282, 63)` `float32` — 21 landmarks in pixels `(x*w, y*h, z*w)`, wrist-centred (landmark 0), divided by `||landmark[9] - landmark[0]||`.
   - `y`: `(60282,)` `int64` — class index into `class_names`.
   - `class_names`: `(26,)` `<U1` — `['A'..'Z']`.
   - `source_files`: `(60282,)` `<U11`.
   - `handedness`: `(60282,)` `<U5` (`Left`/`Right`).
   - `handedness_score`: `(60282,)` `float32`.
2. `alphabet_landmarks_raw.npz` (`26.8 MB`, `allow_pickle=False`):
   - `landmarks_img`: `(60282, 21, 3)` `float32` — raw MediaPipe normalized image landmarks.
   - `landmarks_world`: `(60282, 21, 3)` `float32` — raw MediaPipe 3D world landmarks (great for stronger 3D features/augmentation/PyTorch models).
   - `frame_w`, `frame_h`: `(60282,)` `int32`.
   - `source_files`: `(60282,)` `<U11`, `y`: `(60282,)` `int64`, `class_names`: `(26,)` `<U1`, `format_version`: scalar `int32` (`2`).
3. Metadata: `labels.json`, `feature_spec.json`, `detection_report.csv`.

*(If you also want to train the 13-word GRU on the cluster, upload `data/sanket_data/{sanket_words.npz,labels.json,feature_spec.json,meta.csv}` (~10 MB). Raw user sessions in `data/own_letters/*.npz` can also be uploaded once recorded.)*

## 4. Local Baseline Result (Kaggle-Only)
- Saved to: `models/letters/kaggle_az_mlp/` (git-ignored)
- Command:
  ```powershell
  python scripts\train_letters.py --dataset data\alphabet_data\alphabet_landmarks.npz --dataset-only --classes A-Z --feature dist_xyz --model mlp --no-mirror-aug --seed 0 --out models\letters\kaggle_az_mlp
  ```
- **Score (80/20 stratified, 12,057 test samples):** `97.56%` (`ds_raw = ds_mirrored = 0.9756`), `0.037 ms/sample` (training took `3m 57s` on laptop CPU).
- **Top confusions:** `I -> J` (33), `J -> I` (22), `N -> M` (9), `M -> N` (8), `U -> R` (7).
- **Caveat:** Single Kaggle signer + plain background + near-duplicate frames, so **97.56% is optimistic** for live webcam use. Real-world improvement should prioritize cross-person generalization (3D/world-landmark features, strong augmentation, jitter/noise/perspective, and mixing in own webcam sessions with a locked held-out test session).

## 5. Compatibility Contract for the Live App
Whatever model the supercomputer trains, the local webcam app loads it via `LetterClassifier.load(model_dir)` (`src/sanket/letters.py`) expecting:
- `model.joblib` (scikit-learn estimator with `predict_proba`), **or** a matching wrapper if switching to PyTorch.
- `labels.json` (`{class_name: int_id}`).
- `feature_spec.json` containing `"feature_variant"` matching a variant in `src/sanket/letter_features.py` (e.g. `xyz63`, `xy42`, `dist_xyz`, `bones_xyz`, `rot_aligned`, etc.) — `LetterClassifier.predict(features63)` automatically transforms the base 63-d live vector using `feature_variant`.
- Note on mirroring: `dist_xyz` (210 pairwise 3D distances) is already mirror-invariant, so **do not** duplicate rows with mirror augmentation when using `dist_xyz`; do use mirror augmentation for coordinate/bone variants (`xyz63`, `xy42`, `bones_*`, `rot_aligned`).
- Raw live frames are processed **non-mirrored**; only the visual preview is mirrored.
- To become the default model in the Streamlit app, save the final model to `models/letters/demo/` (or update `DEFAULT_LETTER_MODEL_DIR` in `src/sanket/config.py`).

## 6. Key Files for the Cluster Agent to Read First
- `src/sanket/letters.py` — `LetterClassifier`, loaders, mirroring, locked-test helpers.
- `src/sanket/letter_features.py` — feature transform definitions.
- `scripts/train_letters.py` — current CLI training entrypoint.
- `docs/cluster.md`, `jobs/train.sbatch`, `requirements-train.txt`.
- `docs/decisions.md`, `docs/PROJECT_CONTEXT.md`.
