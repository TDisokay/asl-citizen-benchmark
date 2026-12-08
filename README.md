# ASL Citizen Benchmark

Research code comparing isolated sign language recognition from RGB video
and skeletal landmarks on ASL Citizen:

- **R3D-18:** 3D convolutions on RGB clips.
- **Video Swin-T:** windowed self-attention on RGB clips.
- **ST-GCN:** graph convolutions on 75 MediaPipe landmarks.

The training pipeline targets an NVIDIA RTX 4060 with 8 GB VRAM. It includes
frame caching, landmark extraction, training, evaluation, and figure generation.

## Project layout

```text
asl_citizen/                 Python package
  dataset.py                RGB/skeleton datasets and augmentation
  models.py                 R3D-18, Video Swin-T, and ST-GCN
  prepare_splits.py          Split validation and class mapping
  cache_frames.py            RGB frame extraction and caching
  preprocess_skeletons.py    MediaPipe landmark extraction
  train.py                  Training and checkpointing
  evaluate.py               Test-set metrics and profiling
  make_figures.py            Research plots
docs/
  pipeline.md               Full workflow and CLI reference
  reports/                  Paper, final report, and proposal (PDF/DOCX)
  templates/                Original report/proposal templates
  diagrams/                 Training pipeline diagrams
figures/                    Existing research figures
results/
  test_results.json         Existing evaluation results
  history/                  Available partial training history
requirements/
  reference-windows-cu124.txt  Original environment snapshot
pyproject.toml              Package metadata and dependencies
requirements.txt            Full pipeline installation shortcut
```

Local `data/`, `splits/`, `checkpoints/`, caches, and virtual environments are
ignored by Git. They remain on the original machine. The original submission
ZIP is preserved separately in `../archive/`.

## Installation

Use Python 3.10–3.12; the existing local environment uses Python 3.12.
Run commands from this directory. For PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# GPU reference build; use a PyTorch build appropriate for your machine.
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate`. For CPU use, install
the CPU PyTorch wheels instead. GPU training is recommended for the full dataset.

`pip install -e .` installs the core package. Extras `video`, `preprocess`, and
`profile` add Decord, MediaPipe, and fvcore respectively; `requirements.txt`
includes all three. The original Windows dependency snapshot is retained for
reference; it is incomplete (it omitted pandas and MediaPipe) and is not the
portable installation entry point.

## Run the pipeline

Obtain ASL Citizen separately and follow its dataset terms; videos and split
CSVs are not redistributed in this repository. The local layout uses
`data/videos/`, `data/train.csv`, `data/val.csv`, and `data/test.csv`.

```powershell
python -m asl_citizen.prepare_splits --train_csv data/train.csv --val_csv data/val.csv --test_csv data/test.csv --out_dir splits
python -m asl_citizen.cache_frames --video_root data/videos --cache_root data/frame_cache --split_csvs data/train.csv data/val.csv --num_workers 4
python -m asl_citizen.preprocess_skeletons --video_root data/videos --skel_root data/skeletons --num_workers 4
python -m asl_citizen.train --model stgcn --video_root data/videos --skel_root data/skeletons --train_split data/train.csv --val_split data/val.csv --epochs 30 --checkpoint_dir checkpoints --seed 42
python -m asl_citizen.evaluate --model stgcn --checkpoint checkpoints/stgcn/best_stgcn.pt --video_root data/videos --skel_root data/skeletons --test_split data/test.csv --out_dir results
```

See [the full pipeline reference](docs/pipeline.md) for RGB training, extended
ST-GCN training, profiling, figure generation, and troubleshooting. Commands
use `python -m asl_citizen.<module>`; the former `test.py` is now
`asl_citizen.evaluate`.

## Existing results and reproducibility

These are the saved values in [test_results.json](results/test_results.json),
not a new evaluation performed during repository cleanup:

| Model | Top-1 | Top-5 | Parameters (M) | GFLOPs | Latency (ms) |
|---|---:|---:|---:|---:|---:|
| R3D-18 | 47.30% | 77.85% | 34.57 | 81.479 | 17.73 |
| Video Swin-T | 56.84% | 85.74% | 29.95 | 88.064 | 77.95 |
| ST-GCN | 47.77% | 74.74% | 3.87 | 5.735 | 6.06 |

The four existing PNGs in `figures/` and the original reports are preserved.
The available ST-GCN history contains only epochs 1–3; R3D-18 and Swin-T
histories are absent. Complete training curves cannot be regenerated from
these files. A copy of the partial history is retained in
`results/history/stgcn-partial.jsonl`; do not treat it as the complete run.
Model weights are kept locally and excluded from Git.

For a quick check that does not use dataset files or download weights:

```powershell
python -m asl_citizen.train --help
python -m asl_citizen.evaluate --help
python -m asl_citizen.dataset
python -m asl_citizen.models
```

See [the research paper](docs/reports/Research_Paper.pdf) and
[final report](docs/reports/Final_Report.pdf) for the original analysis.
