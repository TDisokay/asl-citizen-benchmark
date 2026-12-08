# Pipeline and command reference

Run these commands from the repository root. See [the README](../README.md) for installation and the current layout.

The existing plots and metrics are archived research outputs. Complete training histories and model weights are not distributed in Git.

### Dataset

The ASL Citizen dataset is *not* redistributed here. Download it from
the NeurIPS 2023 page (Desai et al.). After extraction you should have:

```
asl_citizen/
├── splits/
│   ├── train.csv      # 40,154 rows
│   ├── val.csv        # 10,304 rows
│   └── test.csv       # 32,941 rows
└── videos/
    └── *.mp4          # 83,399 .mp4 files
```

Throughout this README, we assume `$ASL` points at the root of that
directory. Replace the path to match your machine.

---

## End-to-end pipeline

The pipeline has six stages. Each writes a self-contained artefact to disk,
so you can re-run any later stage without redoing earlier ones.

### Step 1 — Validate splits & build the class map

```bash
python -m asl_citizen.prepare_splits \
    --train_csv  $ASL/splits/train.csv \
    --val_csv    $ASL/splits/val.csv \
    --test_csv   $ASL/splits/test.csv \
    --video_root $ASL/videos \
    --out_dir    splits/
```

Produces `splits/class_to_idx.json` (2,731 entries, sorted alphabetically
from the train split). Prints a diagnostics report including signer-overlap
checks (train ∩ val ∩ test must be empty), per-split sample counts, and
out-of-vocabulary glosses. **Run this first** — every downstream script
depends on the same canonical label map.

### Step 2 — Cache RGB frames

```bash
python -m asl_citizen.cache_frames \
    --video_root  $ASL/videos \
    --cache_root  frame_cache/ \
    --split_csvs  $ASL/splits/train.csv $ASL/splits/val.csv \
    --resolution  256 \
    --jpeg_quality 85 \
    --num_workers 4
```

Reads each video once, uniformly subsamples T=32 frames, resizes to 256×256,
JPEG-encodes (quality 85), and pickles the frame buffers as a single
`.cache` file per video. Disk cost: ~384 KB per video, ~18 GB for
train+val (50,458 videos).

The 256 cache resolution serves both R3D-18 (which crops to 112×112 at
training time) and Swin-T (which crops to 224×224); a smaller cache would
not satisfy Swin-T's input requirement.

### Step 3 — Extract skeletal landmarks

```bash
python -m asl_citizen.preprocess_skeletons \
    --video_root $ASL/videos \
    --skel_root  skeletons/ \
    --num_workers 4 \
    --max_resolution 480
```

Per video: uniformly subsamples T=64 frames, runs MediaPipe's three
landmarkers (PoseLandmarker, HandLandmarker, FaceLandmarker), keeps 12
upper-body pose joints + 21 left-hand + 21 right-hand + 21 face-contour
landmarks (75 total), and saves a `(64, 75, 3)` float32 NumPy array
(channels = x, y, confidence). Disk cost: ~12 KB per video, ~1 GB for the
full dataset.

### Step 4 — Train the three models

Each command is a separate run. Per-epoch metrics are appended to
`history.jsonl` so resumed runs continue cleanly. The best checkpoint
(by validation loss) is saved as `best_<model>.pt`.

#### R3D-18 (30 epochs)

```bash
python -m asl_citizen.train \
    --model r3d18 \
    --video_root $ASL/videos \
    --frame_cache frame_cache/ \
    --train_split $ASL/splits/train.csv \
    --val_split   $ASL/splits/val.csv \
    --epochs 30 \
    --warmup_epochs 5 \
    --num_workers 4 \
    --checkpoint_dir checkpoints \
    --seed 42
```

Phase 1 (epochs 1–5): backbone frozen, head LR 1e-2.
Phase 2 (epochs 6–30): backbone unfrozen, backbone LR 1e-4, head LR 1e-3.
ReduceLROnPlateau (patience 3, factor 0.5). AMP enabled. Physical batch 8,
accumulation 2 → effective batch 16.

#### Video Swin-T (30 epochs)

```bash
python -m asl_citizen.train \
    --model swin_t \
    --video_root $ASL/videos \
    --frame_cache frame_cache/ \
    --train_split $ASL/splits/train.csv \
    --val_split   $ASL/splits/val.csv \
    --epochs 30 \
    --warmup_epochs 1 \
    --num_workers 4 \
    --checkpoint_dir checkpoints \
    --seed 42
```

Note `--warmup_epochs 1` (not 5): preliminary runs showed Swin-T's
high-resolution feature hierarchy stagnates at near-chance accuracy if the
backbone stays frozen for longer. AMP + gradient checkpointing enabled.
Physical batch 2, accumulation 8 → effective batch 16.

#### ST-GCN (80 epochs)

```bash
# First pass: 30 epochs (matches the unified protocol)
python -m asl_citizen.train \
    --model stgcn \
    --video_root $ASL/videos \
    --skel_root  skeletons/ \
    --train_split $ASL/splits/train.csv \
    --val_split   $ASL/splits/val.csv \
    --epochs 30 \
    --num_workers 4 \
    --checkpoint_dir checkpoints \
    --seed 42

# Continue to 80 epochs (where ST-GCN actually converges)
python -m asl_citizen.train \
    --model stgcn \
    --video_root $ASL/videos \
    --skel_root  skeletons/ \
    --train_split $ASL/splits/train.csv \
    --val_split   $ASL/splits/val.csv \
    --epochs 80 \
    --num_workers 4 \
    --checkpoint_dir checkpoints \
    --resume checkpoints/stgcn/epoch_30_stgcn.pt \
    --seed 42
```

ST-GCN trains from scratch (no pretrained checkpoint exists for the
75-node ASL-specific topology), uses a uniform LR of 1e-4, and runs in
float32 (skeletal tensors don't benefit from AMP and the einsum over the
3-partition adjacency stack is numerically unstable in float16). Physical
batch 16, no accumulation. The scheduler triggers at epochs 69, 75, and 80
in the reference run; the best validation checkpoint lands at epoch 76.

### Step 5 — Evaluate on the test split

Pass all three checkpoints in one invocation; this guarantees the latency
measurements are taken consecutively on the same warm GPU:

```bash
python -m asl_citizen.evaluate \
    --model      r3d18 swin_t stgcn \
    --checkpoint checkpoints/r3d18/best_r3d18.pt \
                 checkpoints/swin_t/best_swin_t.pt \
                 checkpoints/stgcn/best_stgcn.pt \
    --video_root $ASL/videos \
    --skel_root  skeletons/ \
    --frame_cache frame_cache/ \
    --test_split $ASL/splits/test.csv \
    --num_workers 4 \
    --out_dir results/
```

Prints Tables III (recognition accuracy) and IV (efficiency) and saves
`results/test_results.json`. Latency is averaged over 100 forward passes
after a 10-pass warm-up. GFLOPs are reported via `fvcore` if installed.

### Step 6 — Generate figures

```bash
python -m asl_citizen.make_figures \
    --r3d18_history checkpoints/r3d18/history.jsonl \
    --swin_history  checkpoints/swin_t/history.jsonl \
    --stgcn_history checkpoints/stgcn/history.jsonl \
    --test_results  results/test_results.json \
    --out_dir       figures/
```

Produces all four figures referenced in the paper:

- `figure1_loss.png` — train/val cross-entropy across the 30-epoch unified horizon
- `figure2_accuracy.png` — validation top-1 accuracy across the same horizon
- `figure3_stgcn_extended.png` — ST-GCN's full 1–80 epoch trajectory (loss + accuracy panels, LR-reduction markers, best-checkpoint indicator)
- `figure4_scatter.png` — accuracy–efficiency frontier on log-x GFLOPs

---

## Per-script reference

### `prepare_splits.py`

Validates the three official ASL Citizen split CSVs, checks file presence on
disk if `--video_root` / `--skel_root` are passed, and writes a canonical
2,731-class gloss-to-integer map built from the train split alone. Also
verifies that the three splits are signer-disjoint.

| Argument        | Required | Default | Description |
|-----------------|----------|---------|-------------|
| `--train_csv`   | Yes      |         | Path to `train.csv` |
| `--val_csv`     | Yes      |         | Path to `val.csv` |
| `--test_csv`    | Yes      |         | Path to `test.csv` |
| `--video_root`  | No       | None    | If set, checks raw videos exist on disk |
| `--skel_root`   | No       | None    | If set, checks `<stem>.npy` files exist on disk |
| `--out_dir`     | No       | `splits` | Output directory for `class_to_idx.json` |

### `cache_frames.py`

Pre-extracts T=32 uniformly-subsampled frames per video, resizes to
`--resolution × --resolution`, JPEG-encodes at `--jpeg_quality`, and pickles
the frame buffers as `<stem>.cache`. Eliminates per-epoch video decoding.

| Argument         | Required | Default | Description |
|------------------|----------|---------|-------------|
| `--video_root`   | Yes      |         | Raw video directory |
| `--cache_root`   | Yes      |         | Output directory for `.cache` files |
| `--split_csvs`   | Yes      |         | One or more CSVs whose videos to cache (train.csv val.csv) |
| `--resolution`   | No       | 256     | Square cache resolution (must be ≥ 224 for Swin-T) |
| `--jpeg_quality` | No       | 85      | JPEG quality (1–100) |
| `--num_workers`  | No       | 4       | Parallel extraction workers |
| `--overwrite`    | No       | False   | Re-cache already-cached videos |

### `preprocess_skeletons.py`

MediaPipe Tasks API extraction of 75-keypoint skeletons (12 pose + 21 left
hand + 21 right hand + 21 face contour) over T=64 uniformly-subsampled
frames per video. Output: `(64, 75, 3)` float32 `.npy` array per video.

| Argument          | Required | Default | Description |
|-------------------|----------|---------|-------------|
| `--video_root`    | Yes      |         | Raw video directory |
| `--skel_root`     | Yes      |         | Output directory for `.npy` files |
| `--num_workers`   | No       | 4       | Parallel extraction workers |
| `--max_resolution`| No       | 480     | Downscale longest edge before MediaPipe (0 disables) |
| `--overwrite`     | No       | False   | Re-extract already-processed videos |
| `--pose_model`    | No       | auto    | Path to PoseLandmarker `.task` (auto-downloaded if absent) |
| `--hand_model`    | No       | auto    | Path to HandLandmarker `.task` |
| `--face_model`    | No       | auto    | Path to FaceLandmarker `.task` |

### `train.py`

Unified training loop for all three architectures. AMP for the RGB models,
float32 for ST-GCN. Gradient accumulation tuned per model to a shared
effective batch size of 16. ReduceLROnPlateau (patience 3, factor 0.5).
Per-epoch metrics appended to `history.jsonl`; best-validation-loss
checkpoint saved as `best_<model>.pt`; periodic snapshots every 5 epochs
as `epoch_NN_<model>.pt`.

| Argument           | Required | Default       | Description |
|--------------------|----------|---------------|-------------|
| `--model`          | Yes      |               | One of `r3d18`, `swin_t`, `stgcn` |
| `--video_root`     | Yes      |               | Raw video directory |
| `--train_split`    | Yes      |               | Path to `train.csv` |
| `--val_split`      | Yes      |               | Path to `val.csv` |
| `--skel_root`      | No       | None          | Required for `stgcn` |
| `--frame_cache`    | No       | None          | Recommended for RGB models (3-4× speedup) |
| `--epochs`         | No       | 30            | Maximum epochs (use 80 for ST-GCN convergence) |
| `--warmup_epochs`  | No       | 5             | Phase-1 head-only epochs (use 1 for `swin_t`) |
| `--num_workers`    | No       | 4             | DataLoader workers |
| `--checkpoint_dir` | No       | `checkpoints` | Root of per-model checkpoint subdirectories |
| `--skip_profile`   | No       | False         | Skip the pre-training GFLOPs/latency profile |
| `--seed`           | No       | None          | Random seed; if None, training is non-deterministic |
| `--resume`         | No       | None          | Path to a `.pt` checkpoint to resume from |

The training loop scales physical batch size and gradient accumulation steps
per model to fit 8 GB VRAM:

| Model     | Physical BS | Accum | Effective BS | AMP        |
|-----------|------------:|------:|-------------:|------------|
| `r3d18`   | 8           | 2     | 16           | float16    |
| `swin_t`  | 2           | 8     | 16           | float16 + grad-checkpointing |
| `stgcn`   | 16          | 1     | 16           | float32    |

### `asl_citizen/evaluate.py`

Loads each model's best checkpoint, profiles GFLOPs (via `fvcore`) and
latency (100 timed runs after a 10-run warm-up), and runs full inference
over the test split for top-1, top-5, and cross-entropy loss. Prints
Tables III and IV; writes `test_results.json`.

| Argument        | Required | Default   | Description |
|-----------------|----------|-----------|-------------|
| `--model`       | Yes      |           | One or more of `r3d18 swin_t stgcn` (space-separated) |
| `--checkpoint`  | Yes      |           | Matching list of checkpoint paths (one per `--model`) |
| `--video_root`  | Yes      |           | Raw video directory |
| `--test_split`  | Yes      |           | Path to `test.csv` |
| `--skel_root`   | No       | None      | Required for `stgcn` |
| `--frame_cache` | No       | None      | Recommended for RGB models |
| `--num_workers` | No       | 4         | DataLoader workers |
| `--out_dir`     | No       | `results` | Output directory for `test_results.json` |

### `make_figures.py`

Reproduces all four figures from JSONL training histories and
`test_results.json`. No retraining required.

| Argument          | Required | Default                                | Description |
|-------------------|----------|----------------------------------------|-------------|
| `--r3d18_history` | No       | `checkpoints/r3d18/history.jsonl`      | R3D-18 per-epoch metrics |
| `--swin_history`  | No       | `checkpoints/swin_t/history.jsonl`     | Swin-T per-epoch metrics |
| `--stgcn_history` | No       | `checkpoints/stgcn/history.jsonl`      | ST-GCN per-epoch metrics |
| `--test_results`  | No       | `results/test_results.json`            | Output of `asl_citizen/evaluate.py` |
| `--out_dir`       | No       | `figures`                              | PNG output directory |

### `dataset.py` and `models.py`

Library modules — not invoked directly. Each has a smoke test under
`if __name__ == "__main__"` that you can run as a sanity check
(`python -m asl_citizen.dataset`, `python -m asl_citizen.models`).

---

## Troubleshooting & known issues

### `CUDA out of memory` on Swin-T

Two-sample physical batches plus gradient checkpointing already sit very
close to the 8 GB ceiling. If you OOM:

1. Confirm no other GPU processes (`nvidia-smi`).
2. Lower `--num_workers` to 2 — DataLoader workers each hold an open
   `decord` context and a small CUDA caching pool.
3. As a last resort, reduce Swin-T's spatial input by editing
   `dataset.SPATIAL_SIZE["swin_t"]` from `(224, 224)` to `(192, 192)` —
   accuracy will drop ~1–2 pp but the model will fit.

### `decord` import error on Linux

`decord` requires `libavcodec`. On Ubuntu:

```bash
sudo apt-get install ffmpeg libavcodec-extra
pip install decord
```

If `decord` still fails, the skeleton pipeline falls back to OpenCV
automatically; for RGB training you can use `--frame_cache` to bypass
`decord` entirely.

### `MediaPipe` task models not downloading

The first run of `preprocess_skeletons.py` fetches three `.task` files from
Google's CDN. If your environment blocks outbound HTTPS, download them
manually and pass `--pose_model`, `--hand_model`, `--face_model` with
local paths. The exact URLs are constructed in
`preprocess_skeletons._default_model_path`.

### ST-GCN `nan` loss in early epochs

ST-GCN trains in float32 specifically because the einsum over the
three-partition adjacency stack is numerically unstable under float16. If
you have manually re-enabled AMP for ST-GCN, expect `nan` losses within the
first few epochs. Disable AMP for ST-GCN.

### Validation accuracy near 0% during Phase 1 of Swin-T

Expected. With 2,731 classes and a frozen backbone, Phase 1 runs at near
chance (~0.04%–0.5% top-1) for the single epoch it lasts. Real learning
starts at epoch 2 once the backbone is unfrozen. If you accidentally pass
`--warmup_epochs 5` for Swin-T (the R3D-18 setting), Phase 1 will stagnate
for all 5 epochs — use `--warmup_epochs 1` for Swin-T.

### Resumed runs produce a duplicated first epoch in `history.jsonl`

`train.py` deletes `history.jsonl` only when starting fresh (no
`--resume`). On resume it appends, so duplicated epoch numbers can appear
if you resume from a checkpoint older than the latest entry. The
duplicates are harmless — `make_figures.py` sorts by `(epoch, seed)` and
both `train.py` and `asl_citizen/evaluate.py` use only the *latest* `best_<model>.pt`.

### `class_to_idx` mismatch between training and test

Training builds its class map from the training CSV and stores it inside
best checkpoints. Evaluation uses that embedded mapping first, then looks
for `class_to_idx.json` in the parent directory of `--video_root` (for the
local layout, `data/class_to_idx.json`). The file generated in `splits/` by
`prepare_splits` is not automatically read by training. Keep the training
CSV and checkpoint mapping consistent when evaluating.

### Latency numbers differ between machines

The saved timings in `results/test_results.json` are hardware dependent.
The original reports may contain measurements from different runs. Always
measure on the target device before comparing deployment latency.

### Posture-dependent skeleton normalization bias

The shoulder-width scale normalization in `dataset.normalize_skeleton`
assumes the signer faces the camera squarely. When the signer rotates by
angle θ about the vertical axis, apparent shoulder width shrinks by
cos(θ), inflating normalized hand trajectories by the same factor. The
current pipeline doesn't correct this; it's flagged in §III.A of the
paper and §5.2 of the report as a known limitation.
