"""Pre-extract and JPEG-compress subsampled RGB frames.

Eliminates the decord video-decoding bottleneck from the training loop by
reading each video once, uniformly subsampling T=32 frames, resizing to a
shared cache resolution (default 256x256), and storing the JPEG-compressed
frames as a single lightweight .cache file per video.

Disk cost at quality 85, 256x256:
    ~12 KB/frame x 32 frames ≈ 384 KB per video
    Train+val (50,458 videos) ≈ 18 GB
"""

from __future__ import annotations

import argparse
import csv
import logging
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Set, Tuple

import numpy as np
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

RGB_T: int = 32


def uniform_temporal_subsample(total_frames: int, target_t: int) -> np.ndarray:
    """Generates equidistant frame indices for temporal subsampling.

    Args:
        total_frames: Total number of frames in the video.
        target_t: Target number of frames to subsample.

    Returns:
        Array of frame indices. Returns all indices if total_frames < target_t.
    """
    if total_frames >= target_t:
        return np.linspace(0, total_frames - 1, target_t, dtype=int)
    return np.arange(total_frames)


def collect_video_stems(split_csvs: List[str]) -> Set[str]:
    """Parses split CSVs and returns the set of video filenames to cache.

    Args:
        split_csvs: List of paths to CSV files containing dataset splits.

    Returns:
        Set of video filenames (stems).
    """
    stems: Set[str] = set()
    for csv_path in split_csvs:
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                stems.add(row["Video file"].strip())
    return stems


def _cache_one_video(args: Tuple[str, str, int, int]) -> Tuple[str, bool, str]:
    """Reads a video, subsamples, resizes, JPEG-encodes, and saves to cache.

    Args:
        args: Packed tuple containing:
            video_path: Full path to the video file.
            cache_path: Full path to the output .cache file.
            resolution: Target spatial size (square).
            jpeg_quality: JPEG quality (1-100).

    Returns:
        Tuple of (video_path, success_boolean, error_message).
    """
    video_path, cache_path, resolution, jpeg_quality = args
    try:
        # Inline imports are used here to avoid multiprocessing pickling issues
        # and to isolate dependency failures to the worker process.
        import cv2
        from decord import VideoReader, cpu

        vr = VideoReader(video_path, ctx=cpu(0))
        total = len(vr)
        indices = uniform_temporal_subsample(total, RGB_T)
        frames = vr.get_batch(indices.tolist()).asnumpy()

        if frames.shape[0] < RGB_T:
            pad_count = RGB_T - frames.shape[0]
            last = frames[-1:].repeat(pad_count, axis=0)
            frames = np.concatenate([frames, last], axis=0)

        encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        jpeg_buffers: List[bytes] = []
        for t in range(RGB_T):
            frame = cv2.resize(frames[t], (resolution, resolution))
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(".jpg", frame_bgr, encode_params)
            if not ok:
                raise RuntimeError(f"JPEG encode failed for frame {t}")
            jpeg_buffers.append(buf.tobytes())

        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(jpeg_buffers, f, protocol=pickle.HIGHEST_PROTOCOL)

        return video_path, True, ""

    except Exception as exc:
        return video_path, False, str(exc)


def run(
    video_root: str,
    cache_root: str,
    split_csvs: List[str],
    resolution: int = 256,
    jpeg_quality: int = 85,
    num_workers: int = 4,
    overwrite: bool = False,
) -> None:
    """Main execution pipeline for caching video frames.

    Args:
        video_root: Root directory of raw videos.
        cache_root: Output directory for .cache files.
        split_csvs: List of split CSV files whose videos should be cached.
        resolution: Cache resolution (square). Must be >= largest model crop (224).
        jpeg_quality: JPEG quality (1-100).
        num_workers: Parallel worker processes.
        overwrite: Overwrite existing .cache files.
    """
    video_root_path = Path(video_root)
    cache_root_path = Path(cache_root)
    cache_root_path.mkdir(parents=True, exist_ok=True)

    stems = collect_video_stems(split_csvs)
    logger.info(f"Videos referenced in split CSVs: {len(stems):,}")

    jobs: List[Tuple[str, str, int, int]] = []
    skipped = 0
    missing = 0
    for video_file in stems:
        vpath = video_root_path / video_file
        if not vpath.exists():
            missing += 1
            continue
        stem = Path(video_file).stem
        cpath = cache_root_path / (stem + ".cache")
        if cpath.exists() and not overwrite:
            skipped += 1
            continue
        jobs.append((str(vpath), str(cpath), resolution, jpeg_quality))

    logger.info(
        f"Jobs: {len(jobs):,} to process | "
        f"{skipped:,} already cached | "
        f"{missing:,} videos not found on disk"
    )
    if not jobs:
        logger.info("Nothing to do.")
        return

    failed: List[str] = []
    if num_workers <= 1:
        for job in tqdm(jobs, desc="Caching frames", unit="video"):
            vpath, ok, err = _cache_one_video(job)
            if not ok:
                logger.error(f"FAILED {vpath}: {err}")
                failed.append(vpath)
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as pool:
            futures = {pool.submit(_cache_one_video, j): j[0] for j in jobs}
            with tqdm(total=len(jobs), desc="Caching frames", unit="video") as pbar:
                for fut in as_completed(futures):
                    vpath, ok, err = fut.result()
                    pbar.update(1)
                    if not ok:
                        logger.error(f"FAILED {vpath}: {err}")
                        failed.append(vpath)

    total_size = sum(f.stat().st_size for f in cache_root_path.glob("*.cache"))
    logger.info(
        f"Done. Cached: {len(jobs) - len(failed):,} / {len(jobs):,} | "
        f"Failures: {len(failed)} | "
        f"Cache size: {total_size / 1e9:.1f} GB"
    )
    if failed:
        fail_log = cache_root_path / "_failed.txt"
        fail_log.write_text("\n".join(failed))
        logger.warning(f"Failed list saved to {fail_log}")


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    p = argparse.ArgumentParser(
        description="Pre-extract and JPEG-cache subsampled video frames.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--video_root", required=True, help="Root directory of raw videos.")
    p.add_argument("--cache_root", required=True, help="Output directory for .cache files.")
    p.add_argument(
        "--split_csvs", nargs="+", required=True,
        help="Split CSV files whose videos should be cached (e.g. train.csv val.csv).",
    )
    p.add_argument("--resolution", type=int, default=256,
                   help="Cache resolution (square). Must be >= largest model crop (224).")
    p.add_argument("--jpeg_quality", type=int, default=85,
                   help="JPEG quality (1-100). Lower = less disk, slightly more artifacts.")
    p.add_argument("--num_workers", type=int, default=4, help="Parallel worker processes.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing .cache files.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        video_root=args.video_root,
        cache_root=args.cache_root,
        split_csvs=args.split_csvs,
        resolution=args.resolution,
        jpeg_quality=args.jpeg_quality,
        num_workers=args.num_workers,
        overwrite=args.overwrite,
    )
