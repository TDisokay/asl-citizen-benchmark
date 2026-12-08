"""ASL Citizen Dataset: DataLoaders, decord integration, and augmentations.

Modality streams:
  * RGB: T=32 frames, decord online access or pre-cached JPEG frames
  * Skeleton: T=64 keypoints (.npy/.pt), pre-extracted via preprocess_skeletons.py
"""

from __future__ import annotations

import pickle
import random
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# Optional dependency: decord is only required if not using the pre-cached JPEG frames.
try:
    import decord
    from decord import VideoReader, cpu
    decord.bridge.set_bridge("torch")
    _HAS_DECORD = True
except ImportError:
    _HAS_DECORD = False


NUM_CLASSES: int = 2_731       # ASL Citizen vocabulary size
RGB_T: int = 32                # RGB temporal target
SKEL_T: int = 64               # Skeleton temporal target
NUM_KEYPOINTS: int = 75        # 12 upper-body + 21 left hand + 21 right hand + 21 face contour

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

ModelType = Literal["r3d18", "swin_t", "stgcn"]

# Spatial resolution per model
SPATIAL_SIZE: Dict[ModelType, Tuple[int, int]] = {
    "r3d18":  (112, 112),
    "swin_t": (224, 224),
}


def uniform_temporal_subsample(total_frames: int, target_t: int) -> np.ndarray:
    """Returns frame indices via uniform subsampling.

    If total_frames > target_t: equidistant indices.
    If total_frames <= target_t: all frames + final-frame replication handled
    downstream (returns all available indices; caller pads).

    Args:
        total_frames: The total number of frames available.
        target_t: The target sequence length.

    Returns:
        Array of selected frame indices.
    """
    if total_frames >= target_t:
        indices = np.linspace(0, total_frames - 1, target_t, dtype=int)
    else:
        indices = np.arange(total_frames)
    return indices


def pad_sequence_to_t(tensor: torch.Tensor, target_t: int, dim: int = 0) -> torch.Tensor:
    """Replicates the final frame along a given dimension until length equals target_t.

    Args:
        tensor: The input tensor to pad.
        target_t: The target length for the specified dimension.
        dim: The dimension along which to pad. Defaults to 0.

    Returns:
        The padded tensor.
    """
    current = tensor.shape[dim]
    if current >= target_t:
        return tensor
    reps = target_t - current
    last = tensor.select(dim, current - 1).unsqueeze(dim)
    padding = last.expand(*[-1 if i != dim else reps for i in range(tensor.dim())])
    return torch.cat([tensor, padding], dim=dim)


def build_rgb_transforms(
    model_type: ModelType,
    split: Literal["train", "val", "test"],
) -> transforms.Compose:
    """Creates per-split spatial augmentations for RGB frames.

    Args:
        model_type: The model architecture (dictates crop size).
        split: The dataset split ("train", "val", or "test").

    Returns:
        A composed torchvision transform to be applied per-frame.
    """
    h, w = SPATIAL_SIZE[model_type]
    assert h > 0, f"build_rgb_transforms called with skeleton-only model '{model_type}'"

    if split == "train":
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomResizedCrop((h, w), scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    else:
        return transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((h, w)),
            transforms.CenterCrop((h, w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


def skeleton_joint_jitter(
    skel: torch.Tensor,
    std: float = 0.01,
) -> torch.Tensor:
    """Adds i.i.d. Gaussian noise to skeleton x/y coordinates.

    Args:
        skel: Tensor of shape (T, N, C) where C=3 (x, y, confidence).
        std: Standard deviation of the Gaussian noise. Defaults to 0.01.

    Returns:
        Augmented tensor of the same shape.
    """
    noise = torch.zeros_like(skel)
    noise[..., :2] = torch.randn_like(skel[..., :2]) * std
    return skel + noise


def skeleton_temporal_mask(
    skel: torch.Tensor,
    mask_ratio: float = 0.05,
) -> torch.Tensor:
    """Randomly zero-out a fraction of temporal frames.

    Args:
        skel: Tensor of shape (T, N, C).
        mask_ratio: Fraction of frames to mask. Defaults to 0.05.

    Returns:
        Tensor of the same shape with zeroed frames.
    """
    t = skel.shape[0]
    num_masked = max(1, int(t * mask_ratio))
    masked_indices = random.sample(range(t), num_masked)
    out = skel.clone()
    out[masked_indices] = 0.0
    return out


def normalize_skeleton(skel: torch.Tensor) -> torch.Tensor:
    """Applies scale-invariant skeleton normalization.

    Translation: subtract midpoint of left-shoulder (idx 0) and right-shoulder (idx 1).
    Scale: divide by Euclidean distance between shoulders.
    Frames where the pose was not detected are zeroed out entirely.

    Keypoint layout (75 total):
        [0..11]   -> 12 upper-body
        [12..32]  -> 21 left hand
        [33..53]  -> 21 right hand
        [54..74]  -> 21 face contour

    Args:
        skel: Tensor of shape (T, N, C) with C>=2 (x, y, ...).

    Returns:
        Normalized tensor of the same shape.
    """
    LEFT_SHOULDER  = 0
    RIGHT_SHOULDER = 1

    ls = skel[:, LEFT_SHOULDER,  :2]   # (T, 2)
    rs = skel[:, RIGHT_SHOULDER, :2]   # (T, 2)

    midpoint = (ls + rs) / 2.0         # (T, 2)
    distance = torch.norm(rs - ls, dim=-1, keepdim=True)  # (T, 1)

    # Valid frames have distance > 0.01 (MediaPipe coords span [0,1])
    valid = (distance > 0.01).float()   # (T, 1)
    distance = distance.clamp(min=0.01)

    out = skel.clone()
    out[..., :2] = (skel[..., :2] - midpoint.unsqueeze(1)) / distance.unsqueeze(1)
    out = out * valid.unsqueeze(1)

    return out


class ASLCitizenDataset(Dataset):
    """Unified dataset returning (rgb, skeleton, label) or subsets thereof.

    The `model_type` controls the RGB spatial resolution and which modalities
    are actively loaded. Frame caching is heavily prioritized if a cache root
    is provided.

    Args:
        samples: List of tuples containing (video_path, skel_path_or_None, class_idx).
        model_type: Architecture type ("r3d18", "swin_t", "stgcn").
        split: Split identifier ("train", "val", "test"). Defaults to "train".
        return_rgb: Whether to load and return RGB frames. Defaults to True.
        return_skel: Whether to load and return skeleton data. Defaults to True.
        frame_cache_root: Directory containing pre-cached JPEG frames. If provided,
            loads from here instead of decoding video with decord.
    """

    def __init__(
        self,
        samples: List[Tuple[str, Optional[str], int]],
        model_type: ModelType,
        split: Literal["train", "val", "test"] = "train",
        return_rgb: bool = True,
        return_skel: bool = True,
        frame_cache_root: Optional[str] = None,
    ) -> None:
        super().__init__()
        self.samples     = samples
        self.model_type  = model_type
        self.split       = split
        self.return_rgb  = return_rgb and model_type in ("r3d18", "swin_t")
        self.return_skel = return_skel
        self.frame_cache_root = Path(frame_cache_root) if frame_cache_root else None

        if self.return_rgb:
            self.rgb_transform = build_rgb_transforms(model_type, split)

    def _load_rgb(self, video_path: str) -> torch.Tensor:
        """Loads RGB frames from cache if available, falling back to decord."""
        if self.frame_cache_root is not None:
            stem = Path(video_path).stem
            cache_path = self.frame_cache_root / (stem + ".cache")
            if cache_path.exists():
                return self._load_rgb_cached(str(cache_path))

        if not _HAS_DECORD:
            raise RuntimeError(
                f"No cache file for '{video_path}' and decord is not installed. "
                "Either run cache_frames.py first or install decord."
            )
        return self._load_rgb_video(video_path)

    def _load_rgb_video(self, video_path: str) -> torch.Tensor:
        """Reads video online via decord and applies transforms."""
        vr = VideoReader(video_path, ctx=cpu(0))
        total = len(vr)
        indices = uniform_temporal_subsample(total, RGB_T)
        frames = vr.get_batch(indices.tolist())

        frames = pad_sequence_to_t(frames, RGB_T, dim=0)

        processed = torch.stack(
            [self.rgb_transform(frames[t].numpy()) for t in range(RGB_T)],
            dim=0,
        )

        return processed.permute(1, 0, 2, 3).contiguous()

    def _load_rgb_cached(self, cache_path: str) -> torch.Tensor:
        """Loads and transforms pre-extracted JPEG frames from a cache file."""
        with open(cache_path, "rb") as f:
            jpeg_buffers = pickle.load(f)

        frames: List[torch.Tensor] = []
        for buf in jpeg_buffers:
            arr = cv2.imdecode(
                np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR
            )
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            frames.append(self.rgb_transform(arr))

        processed = torch.stack(frames, dim=0)
        return processed.permute(1, 0, 2, 3).contiguous()

    def _load_skeleton(
        self,
        skel_path: str,
        augment: bool = False,
    ) -> torch.Tensor:
        """Loads pre-extracted skeleton, applying normalization and augmentations.

        Returns:
            Tensor of shape (C, T, N) matching ST-GCN input convention.
        """
        ext = Path(skel_path).suffix
        if ext == ".npy":
            raw = torch.from_numpy(np.load(skel_path)).float()
        elif ext == ".pt":
            raw = torch.load(skel_path, weights_only=True).float()
        else:
            raise ValueError(f"Unsupported skeleton format: {ext}")

        raw = torch.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        t_raw, n, c = raw.shape

        indices = uniform_temporal_subsample(t_raw, SKEL_T)
        skel = raw[indices]
        skel = pad_sequence_to_t(skel, SKEL_T, dim=0)

        skel = normalize_skeleton(skel)

        if augment and self.split == "train":
            skel = skeleton_joint_jitter(skel, std=0.01)
            skel = skeleton_temporal_mask(skel, mask_ratio=0.05)

        # ST-GCN convention: (B, C_in, T, N)
        skel = skel.permute(2, 0, 1).contiguous()
        return skel

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        video_path, skel_path, label = self.samples[idx]
        out: Dict[str, torch.Tensor] = {"label": torch.tensor(label, dtype=torch.long)}

        if self.return_rgb:
            out["rgb"] = self._load_rgb(video_path)

        if self.return_skel and skel_path is not None:
            out["skeleton"] = self._load_skeleton(
                skel_path, augment=(self.split == "train")
            )

        return out

    def __len__(self) -> int:
        return len(self.samples)


def _collect_samples(
    video_root: str,
    skel_root: Optional[str],
    split_file: str,
    class_to_idx: Optional[Dict[str, int]] = None,
) -> Tuple[List[Tuple[str, Optional[str], int]], Dict[str, int]]:
    """Parses an ASL Citizen split CSV and returns samples and class mapping.

    Args:
        video_root: Directory containing raw .mp4 / .mov video files.
        skel_root: Directory containing pre-extracted .npy skeleton files.
        split_file: Path to a train/val/test CSV file.
        class_to_idx: Pre-built label mapping. If None, built from this split.

    Returns:
        Tuple of (samples_list, class_to_idx_dict).
    """
    # Inline import to keep dataloader build lightweight if imported elsewhere
    import csv

    video_root_path = Path(video_root)
    skel_root_path  = Path(skel_root) if skel_root else None

    rows: List[Tuple[str, str]] = []
    with open(split_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            video_file = row["Video file"].strip()
            gloss      = row["Gloss"].strip()
            rows.append((video_file, gloss))

    if class_to_idx is None:
        glosses      = sorted({g for _, g in rows})
        class_to_idx = {g: i for i, g in enumerate(glosses)}

    unseen = {g for _, g in rows if g not in class_to_idx}
    if unseen:
        # Inline import for scope-limited warnings
        import warnings
        warnings.warn(
            f"{len(unseen)} gloss(es) in '{split_file}' not present in "
            f"class_to_idx and will be skipped: {sorted(unseen)[:5]} …"
        )

    samples: List[Tuple[str, Optional[str], int]] = []
    missing_video = 0

    for video_file, gloss in rows:
        if gloss not in class_to_idx:
            continue

        vpath = video_root_path / video_file
        if not vpath.exists():
            missing_video += 1
            continue

        spath: Optional[str] = None
        if skel_root_path is not None:
            stem = Path(video_file).stem
            for ext in (".npy", ".pt"):
                candidate = skel_root_path / (stem + ext)
                if candidate.exists():
                    spath = str(candidate)
                    break

        samples.append((str(vpath), spath, class_to_idx[gloss]))

    if missing_video:
        import warnings
        warnings.warn(
            f"{missing_video} video file(s) listed in '{split_file}' were not "
            f"found under '{video_root}' and have been skipped."
        )

    return samples, class_to_idx


def build_dataloader(
    video_root: str,
    skel_root: Optional[str],
    split_file: str,
    model_type: ModelType,
    split: Literal["train", "val", "test"],
    batch_size: int,
    num_workers: int = 4,
    return_rgb: bool = True,
    return_skel: bool = True,
    class_to_idx: Optional[Dict[str, int]] = None,
    frame_cache_root: Optional[str] = None,
) -> Tuple[DataLoader, Dict[str, int]]:
    """Constructs a PyTorch DataLoader for a given ASL Citizen split.

    Args:
        video_root: Root directory of raw videos.
        skel_root: Root directory of pre-extracted skeleton .npy files.
        split_file: Path to an ASL Citizen CSV.
        model_type: The architecture identifier.
        split: The dataset split ("train", "val", "test").
        batch_size: Physical batch size per step.
        num_workers: DataLoader worker processes.
        return_rgb: Load RGB frames.
        return_skel: Load skeleton data.
        class_to_idx: Pre-built gloss mapping for label consistency.
        frame_cache_root: Directory of .cache files from cache_frames.py.

    Returns:
        Tuple of (DataLoader instance, class_to_idx dictionary).
    """
    samples, class_to_idx = _collect_samples(
        video_root, skel_root, split_file, class_to_idx
    )

    dataset = ASLCitizenDataset(
        samples=samples,
        model_type=model_type,
        split=split,
        return_rgb=return_rgb,
        return_skel=return_skel,
        frame_cache_root=frame_cache_root,
    )

    shuffle = split == "train"
    loader  = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=(split == "train"),
    )
    return loader, class_to_idx


if __name__ == "__main__":
    print("dataset.py — smoke test (skeleton augmentation shapes)")
    dummy_skel = torch.rand(40, 75, 3)
    idx = uniform_temporal_subsample(40, SKEL_T)
    s   = dummy_skel[idx]
    s   = pad_sequence_to_t(s, SKEL_T, dim=0)
    s   = normalize_skeleton(s)
    s   = skeleton_joint_jitter(s)
    s   = skeleton_temporal_mask(s)
    s   = s.permute(2, 0, 1).contiguous()
    assert s.shape == (3, SKEL_T, NUM_KEYPOINTS), f"Unexpected skeleton shape: {s.shape}"
    print(f"  Skeleton tensor shape: {tuple(s.shape)}  OK")
    print("dataset.py loaded successfully.")
