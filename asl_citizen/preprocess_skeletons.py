"""MediaPipe Skeleton Extraction Pipeline.

Extracts 75 keypoints per frame from every video in the ASL Citizen dataset
and saves them as lightweight .npy files (float32), mirroring the video tree.

Keypoint layout (75 total):
    [0 .. 11]  -> 12 upper-body pose joints (PoseLandmarker subset)
    [12 .. 32] -> 21 left-hand joints (HandLandmarker)
    [33 .. 53] -> 21 right-hand joints (HandLandmarker)
    [54 .. 74] -> 21 face-contour landmarks (FaceLandmarker)

Requirements:
    pip install mediapipe opencv-python-headless tqdm
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from mediapipe.tasks.python.vision import (
        FaceLandmarker,
        FaceLandmarkerOptions,
        HandLandmarker,
        HandLandmarkerOptions,
        PoseLandmarker,
        PoseLandmarkerOptions,
        RunningMode,
    )
except ImportError as e:
    raise ImportError(
        "MediaPipe is required. Install via: pip install mediapipe"
    ) from e

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# MediaPipe Pose landmarks 11 through 22
UPPER_BODY_POSE_INDICES: List[int] = [
    11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22
]
assert len(UPPER_BODY_POSE_INDICES) == 12

# 21 representative landmarks from the 478-landmark face mesh
FACE_CONTOUR_INDICES: List[int] = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361,
    288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
]
assert len(FACE_CONTOUR_INDICES) == 21

N_KEYPOINTS: int = 12 + 21 + 21 + 21   # = 75
N_CHANNELS:  int = 3                   # x, y, confidence


def _default_model_path(name: str) -> str:
    """Returns a path to bundled MediaPipe task model, downloading if absent.

    Args:
        name: The filename of the task model.

    Returns:
        Absolute path to the cached model file.
    """
    cache_dir = Path.home() / ".cache" / "mediapipe_models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    local = cache_dir / name

    URLS = {
        "pose_landmarker_lite.task": (
            "https://storage.googleapis.com/mediapipe-models/"
            "pose_landmarker/pose_landmarker_lite/float16/1/"
            "pose_landmarker_lite.task"
        ),
        "hand_landmarker.task": (
            "https://storage.googleapis.com/mediapipe-models/"
            "hand_landmarker/hand_landmarker/float16/1/"
            "hand_landmarker.task"
        ),
        "face_landmarker.task": (
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/"
            "face_landmarker.task"
        ),
    }

    if not local.exists():
        if name not in URLS:
            raise ValueError(f"Unknown model '{name}'. Expected one of: {list(URLS)}")
        import urllib.request
        url = URLS[name]
        logger.info(f"Downloading MediaPipe model: {name} …")
        try:
            urllib.request.urlretrieve(url, local)
        except Exception as exc:
            raise RuntimeError(f"Failed to download '{name}' from {url}: {exc}") from exc
    return str(local)


class SkeletonExtractor:
    """Stateless wrapper around three MediaPipe Tasks landmarkers."""

    def __init__(
        self,
        pose_model_path: Optional[str] = None,
        hand_model_path: Optional[str] = None,
        face_model_path: Optional[str] = None,
    ) -> None:
        """Initializes the MediaPipe models.

        Uses IMAGE mode (stateless, no tracking across frames) because it is
        safer for non-sequential frame access and multi-process environments.
        """
        pose_opts = PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=pose_model_path or _default_model_path("pose_landmarker_lite.task"),
            ),
            running_mode=RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        hand_opts = HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=hand_model_path or _default_model_path("hand_landmarker.task"),
            ),
            running_mode=RunningMode.IMAGE,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        face_opts = FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(
                model_asset_path=face_model_path or _default_model_path("face_landmarker.task"),
            ),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )

        self.pose_det = PoseLandmarker.create_from_options(pose_opts)
        self.hand_det = HandLandmarker.create_from_options(hand_opts)
        self.face_det = FaceLandmarker.create_from_options(face_opts)

    def extract_frame_rgb(self, rgb_frame: np.ndarray) -> np.ndarray:
        """Extracts 75 keypoints from a single RGB frame.

        Args:
            rgb_frame: NumPy array representing the image in RGB format.

        Returns:
            np.ndarray of shape (75, 3) representing (x, y, confidence).
        """
        kp = np.zeros((N_KEYPOINTS, N_CHANNELS), dtype=np.float32)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        pose_result = self.pose_det.detect(mp_image)
        if pose_result.pose_landmarks:
            all_lm = pose_result.pose_landmarks[0]
            for out_idx, src_idx in enumerate(UPPER_BODY_POSE_INDICES):
                if src_idx < len(all_lm):
                    lm = all_lm[src_idx]
                    kp[out_idx] = [lm.x, lm.y, lm.presence]

        hand_result = self.hand_det.detect(mp_image)
        left_written  = False
        right_written = False
        if hand_result.hand_landmarks:
            for h_idx, hand_lm_list in enumerate(hand_result.hand_landmarks):
                handedness = hand_result.handedness[h_idx][0].category_name
                if handedness == "Left" and not left_written:
                    for j, lm in enumerate(hand_lm_list):
                        kp[12 + j] = [lm.x, lm.y, 1.0]
                    left_written = True
                elif handedness == "Right" and not right_written:
                    for j, lm in enumerate(hand_lm_list):
                        kp[33 + j] = [lm.x, lm.y, 1.0]
                    right_written = True

        face_result = self.face_det.detect(mp_image)
        if face_result.face_landmarks:
            all_face_lm = face_result.face_landmarks[0]
            for out_idx, src_idx in enumerate(FACE_CONTOUR_INDICES):
                if src_idx < len(all_face_lm):
                    lm = all_face_lm[src_idx]
                    kp[54 + out_idx] = [lm.x, lm.y, lm.presence]

        return kp

    def extract_video(
        self,
        video_path: str,
        target_t: int = 64,
        max_resolution: int = 480,
    ) -> np.ndarray:
        """Extracts keypoints for subsampled frames of a video.

        Args:
            video_path: Path to the video file.
            target_t: Number of frames to extract.
            max_resolution: Downscales longest edge to this before detection.
                MediaPipe internally resizes anyway, so feeding smaller frames
                saves CPU time. Set 0 to disable.

        Returns:
            np.ndarray of shape (target_t, 75, 3) as float32.
        """
        # Inline import for decord handles graceful fallback to OpenCV if decord
        # is uninstalled, without crashing the entire extraction pipeline.
        try:
            import decord
            from decord import VideoReader, cpu as dcpu
            vr = VideoReader(video_path, ctx=dcpu(0))
            total = len(vr)

            if total >= target_t:
                indices = np.linspace(0, total - 1, target_t, dtype=int)
            else:
                indices = np.arange(total)

            rgb_frames = vr.get_batch(indices.tolist()).asnumpy()
        except ImportError:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise IOError(f"Cannot open video: {video_path}")

            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                all_frames = []
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    all_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                cap.release()
                total = len(all_frames)
                indices = np.linspace(0, total - 1, target_t, dtype=int) if total >= target_t else np.arange(total)
                rgb_frames = np.stack([all_frames[i] for i in indices])
            else:
                indices = np.linspace(0, total - 1, target_t, dtype=int) if total >= target_t else np.arange(total)
                rgb_frames = []
                for idx in indices:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    if ret:
                        rgb_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    else:
                        rgb_frames.append(np.zeros_like(rgb_frames[-1]) if rgb_frames else np.zeros((240, 320, 3), dtype=np.uint8))
                cap.release()
                rgb_frames = np.stack(rgb_frames)

        if len(rgb_frames) == 0:
            logger.warning(f"No frames extracted from {video_path}; returning zeros.")
            return np.zeros((target_t, N_KEYPOINTS, N_CHANNELS), dtype=np.float32)

        if max_resolution > 0:
            h, w = rgb_frames.shape[1], rgb_frames.shape[2]
            if max(h, w) > max_resolution:
                scale = max_resolution / max(h, w)
                new_h, new_w = int(h * scale), int(w * scale)
                rgb_frames = np.stack([cv2.resize(f, (new_w, new_h)) for f in rgb_frames])

        keypoints = [self.extract_frame_rgb(f) for f in rgb_frames]
        result = np.stack(keypoints, axis=0).astype(np.float32)

        if result.shape[0] < target_t:
            pad_count = target_t - result.shape[0]
            last = result[-1:]
            result = np.concatenate([result] + [last] * pad_count, axis=0)

        return result

    def close(self) -> None:
        self.pose_det.close()
        self.hand_det.close()
        self.face_det.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _process_batch(
    args: Tuple[List[Tuple[str, str]], str, str, str, int],
) -> List[Tuple[str, bool, str]]:
    """Processes a batch of videos using a single SkeletonExtractor instance.

    Creating MediaPipe landmarkers is expensive (~1-2 sec). Processing tasks
    in batches rather than individually amortizes this startup cost across
    multiple videos within the multiprocessing worker.
    """
    job_list, pose_model, hand_model, face_model, max_res = args
    extractor = SkeletonExtractor(pose_model, hand_model, face_model)
    results: List[Tuple[str, bool, str]] = []

    for video_path, skel_path in job_list:
        try:
            kp_seq = extractor.extract_video(
                video_path, target_t=64, max_resolution=max_res,
            )
            os.makedirs(os.path.dirname(skel_path), exist_ok=True)
            np.save(skel_path, kp_seq)
            results.append((video_path, True, ""))
        except Exception as exc:
            results.append((video_path, False, str(exc)))

    extractor.close()
    return results


def discover_videos(video_root: str) -> List[Path]:
    """Recursively finds all video files under the video root."""
    exts = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
    return [p for p in Path(video_root).rglob("*") if p.suffix.lower() in exts]


def build_job_list(
    video_root: str,
    skel_root: str,
    overwrite: bool,
) -> List[Tuple[str, str]]:
    """Generates (video_path, skel_path) tuples, skipping existing files."""
    video_root_path = Path(video_root)
    skel_root_path  = Path(skel_root)
    videos = discover_videos(str(video_root_path))
    logger.info(f"Found {len(videos)} video files under '{video_root_path}'.")

    jobs = []
    for vp in videos:
        rel = vp.relative_to(video_root_path).with_suffix("")
        skel_p = skel_root_path / (str(rel) + ".npy")
        if skel_p.exists() and not overwrite:
            continue
        jobs.append((str(vp), str(skel_p)))

    logger.info(
        f"{len(jobs)} videos to process "
        f"({len(videos) - len(jobs)} already done, overwrite={overwrite})."
    )
    return jobs


def run_extraction(
    video_root: str,
    skel_root: str,
    num_workers: int = 4,
    overwrite: bool = False,
    max_resolution: int = 480,
    pose_model: Optional[str] = None,
    hand_model: Optional[str] = None,
    face_model: Optional[str] = None,
) -> None:
    """Orchestrates the parallel extraction pipeline."""
    pose_model = pose_model or _default_model_path("pose_landmarker_lite.task")
    hand_model = hand_model or _default_model_path("hand_landmarker.task")
    face_model = face_model or _default_model_path("face_landmarker.task")

    jobs = build_job_list(video_root, skel_root, overwrite)
    if not jobs:
        logger.info("Nothing to process. Exiting.")
        return

    failed: List[str] = []

    if num_workers <= 1:
        extractor = SkeletonExtractor(pose_model, hand_model, face_model)
        for vp, sp in tqdm(jobs, desc="Extracting skeletons", unit="video"):
            try:
                kp_seq = extractor.extract_video(vp, target_t=64, max_resolution=max_resolution)
                os.makedirs(os.path.dirname(sp), exist_ok=True)
                np.save(sp, kp_seq)
            except Exception as exc:
                logger.error(f"FAILED {vp}: {exc}")
                failed.append(vp)
        extractor.close()
    else:
        CHUNK_SIZE = 50
        actual_workers = min(num_workers, len(jobs))
        chunks = [jobs[i:i + CHUNK_SIZE] for i in range(0, len(jobs), CHUNK_SIZE)]
        logger.info(
            f"Dispatching {len(jobs)} videos in {len(chunks)} chunks "
            f"of ~{CHUNK_SIZE} across {actual_workers} workers"
        )

        batch_args = [
            (chunk, pose_model, hand_model, face_model, max_resolution)
            for chunk in chunks
        ]

        with ProcessPoolExecutor(max_workers=actual_workers) as pool:
            futures = {pool.submit(_process_batch, ba): i for i, ba in enumerate(batch_args)}
            with tqdm(total=len(jobs), desc="Extracting skeletons", unit="video") as pbar:
                for future in as_completed(futures):
                    batch_results = future.result()
                    for vpath, success, err in batch_results:
                        pbar.update(1)
                        if not success:
                            logger.error(f"FAILED {vpath}: {err}")
                            failed.append(vpath)

    logger.info(
        f"Extraction complete. Success: {len(jobs) - len(failed)} / {len(jobs)}. "
        f"Failures: {len(failed)}."
    )
    if failed:
        fail_log = Path(skel_root) / "_failed_videos.txt"
        fail_log.write_text("\n".join(failed))
        logger.warning(f"Failed video list saved to: {fail_log}")


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Pre-extract MediaPipe skeleton keypoints from ASL Citizen videos."
    )
    parser.add_argument("--video_root", required=True, help="Root directory of raw videos.")
    parser.add_argument("--skel_root",  required=True, help="Output directory for .npy skeleton files.")
    parser.add_argument("--num_workers", type=int, default=4, help="Parallel worker processes.")
    parser.add_argument("--max_resolution", type=int, default=480,
                        help="Downscale longest edge before MediaPipe detection (0 = no resize).")
    parser.add_argument("--overwrite",  action="store_true", help="Overwrite existing files.")
    parser.add_argument("--pose_model", default=None, help="Path to PoseLandmarker .task model.")
    parser.add_argument("--hand_model", default=None, help="Path to HandLandmarker .task model.")
    parser.add_argument("--face_model", default=None, help="Path to FaceLandmarker .task model.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_extraction(
        video_root=args.video_root,
        skel_root=args.skel_root,
        num_workers=args.num_workers,
        overwrite=args.overwrite,
        max_resolution=args.max_resolution,
        pose_model=args.pose_model,
        hand_model=args.hand_model,
        face_model=args.face_model,
    )
