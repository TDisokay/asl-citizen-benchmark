"""Main Training Loop for ASL Citizen ISLR.

Features:
  * AMP (torch.amp.autocast) + GradScaler
  * Gradient Accumulation (effective batch size = 16 across all models)
  * tqdm progress bars for train and validation loops
  * ReduceLROnPlateau scheduler
  * fvcore GFLOPs profiling + torch.profiler latency benchmarking
  * Modular model/dataloader selection via CLI

Hardware target: AMD Ryzen 7 5700X, 32 GB RAM, NVIDIA RTX 4060 8 GB VRAM.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from .dataset import build_dataloader, NUM_CLASSES
from .models import get_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# Physical batch size and accumulation steps per model to hit effective BS = 16
BATCH_CONFIG: Dict[str, Tuple[int, int]] = {
    #              (phys_bs, accum_steps)
    "swin_t": (2,  8),
    "r3d18":  (8,  2),
    "stgcn":  (16, 1),
}

# Which modalities each model uses (return_rgb, return_skel)
MODEL_MODALITIES: Dict[str, Tuple[bool, bool]] = {
    "r3d18":  (True,  False),
    "swin_t": (True,  False),
    "stgcn":  (False, True),
}


def set_seed(seed: int) -> None:
    """Seeds Python, NumPy, and PyTorch (CPU + all CUDA devices).

    Args:
        seed: The integer seed value.
    """
    # Inline imports prevent global namespace pollution for modules only needed here.
    import random as _random
    import numpy as _np

    _random.seed(seed)
    _np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Random seed set to {seed}")


def append_history(history_path: Path, record: Dict) -> None:
    """Appends a per-epoch record to a JSON lines file.

    Args:
        history_path: Path to the JSONL file.
        record: Dictionary containing epoch metrics.
    """
    import json
    history_path.parent.mkdir(parents=True, exist_ok=True)
    with open(history_path, "a") as f:
        f.write(json.dumps(record) + "\n")


def profile_model(model: nn.Module, model_name: str, device: torch.device) -> None:
    """Prints GFLOPs (via fvcore) and mean inference latency (via torch.profiler).

    Args:
        model: The model to profile.
        model_name: The architecture identifier.
        device: The compute device.
    """
    logger.info(f"─── Profiling '{model_name}' ───")
    model.eval()

    if model_name in ("r3d18", "swin_t"):
        h = 112 if model_name == "r3d18" else 224
        dummy = torch.randn(1, 3, 32, h, h, device=device)
    else:
        dummy = torch.randn(1, 3, 64, 75, device=device)

    try:
        # Inline import allows graceful degradation if fvcore is missing.
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, dummy)
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        total_gflops = flops.total() / 1e9
        logger.info(f"  GFLOPs : {total_gflops:.3f} G")
    except ImportError:
        logger.warning("  fvcore not installed — skipping GFLOPs count. "
                       "Install with: pip install fvcore")
    except Exception as exc:
        logger.warning(f"  fvcore FLOPs estimation failed: {exc}")

    warmup_runs = 5
    profile_runs = 20
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(profile_runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    mean_latency_ms = elapsed_ms / profile_runs
    logger.info(f"  Latency: {mean_latency_ms:.2f} ms / inference (avg over {profile_runs} runs)")

    model.train()
    logger.info(f"─── End profiling '{model_name}' ───\n")


def _extract_input(batch: Dict[str, torch.Tensor], model_name: str, device: torch.device) -> torch.Tensor:
    """Pulls the correct input tensor from the batch dict."""
    if model_name in ("r3d18", "swin_t"):
        return batch["rgb"].to(device, non_blocking=True)
    return batch["skeleton"].to(device, non_blocking=True)


def train_one_epoch(
    model: nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    accum_steps: int,
    model_name: str,
    use_amp: bool = True,
) -> float:
    """Executes one training epoch with AMP + gradient accumulation.

    Args:
        model: The model to train.
        loader: DataLoader for the training split.
        optimizer: The optimizer.
        scaler: GradScaler for mixed precision.
        criterion: The loss function.
        device: The compute device.
        epoch: Current epoch number.
        accum_steps: Number of micro-batches to accumulate before stepping.
        model_name: The architecture identifier.
        use_amp: Whether to use Automatic Mixed Precision.

    Returns:
        Mean training loss for the epoch.
    """
    model.train()
    running_loss = 0.0
    optimizer.zero_grad(set_to_none=True)

    pbar = tqdm(
        loader,
        desc=f"Epoch {epoch:02d} [Train]",
        unit="batch",
        dynamic_ncols=True,
        leave=False,
    )

    for step, batch in enumerate(pbar):
        inputs = _extract_input(batch, model_name, device)
        labels = batch["label"].to(device, non_blocking=True)

        with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(inputs)
            loss = criterion(logits, labels) / accum_steps

        scaler.scale(loss).backward()

        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        running_loss += loss.item() * accum_steps
        mean_loss = running_loss / (step + 1)
        pbar.set_postfix(loss=f"{mean_loss:.4f}")

    pbar.close()
    return running_loss / len(loader)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    model_name: str,
    use_amp: bool = True,
) -> Tuple[float, float, float]:
    """Executes the validation loop.

    Returns:
        Tuple of (mean_val_loss, top1_accuracy, top5_accuracy).
    """
    model.eval()
    total_loss = 0.0
    correct_top1 = 0
    correct_top5 = 0
    total_samples = 0

    pbar = tqdm(
        loader,
        desc=f"Epoch {epoch:02d} [Val]  ",
        unit="batch",
        dynamic_ncols=True,
        leave=False,
    )

    for batch in pbar:
        inputs = _extract_input(batch, model_name, device)
        labels = batch["label"].to(device, non_blocking=True)

        with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(inputs)
            loss = criterion(logits, labels)

        total_loss += loss.item()

        preds = logits.argmax(dim=1)
        correct_top1 += (preds == labels).sum().item()

        _, top5_preds = logits.topk(5, dim=1, largest=True, sorted=True)
        correct_top5 += (top5_preds == labels.unsqueeze(1)).any(dim=1).sum().item()

        total_samples += labels.size(0)
        pbar.set_postfix(loss=f"{total_loss / (total_samples or 1):.4f}")

    pbar.close()
    mean_loss = total_loss / len(loader)
    top1_acc = correct_top1 / max(total_samples, 1)
    top5_acc = correct_top5 / max(total_samples, 1)
    return mean_loss, top1_acc, top5_acc


def save_checkpoint(
    state: dict,
    checkpoint_dir: str,
    filename: str = "best_model.pt",
) -> None:
    """Saves a model checkpoint dictionary to disk."""
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    path = Path(checkpoint_dir) / filename
    torch.save(state, path)
    logger.info(f"  Checkpoint saved → {path}")


def train(args: argparse.Namespace) -> None:
    """Main training orchestration function."""
    if getattr(args, "seed", None) is not None:
        set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(
            f"GPU: {torch.cuda.get_device_name(0)} — "
            f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM"
        )

    model_name = args.model.lower()
    if model_name not in BATCH_CONFIG:
        raise ValueError(f"Model '{model_name}' not in {list(BATCH_CONFIG)}")

    phys_bs, accum_steps = BATCH_CONFIG[model_name]
    return_rgb, return_skel = MODEL_MODALITIES[model_name]

    logger.info(
        f"Model: {model_name} | Phys BS: {phys_bs} | "
        f"Accum steps: {accum_steps} | Effective BS: {phys_bs * accum_steps}"
    )

    model = get_model(model_name, num_classes=NUM_CLASSES)

    if model_name == "swin_t" and hasattr(model, "features"):
        # Inline import for scope-limited monkey patching
        from torch.utils.checkpoint import checkpoint_sequential
        _orig_features = model.features
        _n_segments = len(_orig_features)

        def _ckpt_features(x: torch.Tensor) -> torch.Tensor:
            return checkpoint_sequential(_orig_features, _n_segments, x, use_reentrant=False)

        model.features.forward = _ckpt_features
        logger.info("Gradient checkpointing ENABLED for swin_t features")

    model = model.to(device)

    if not args.skip_profile:
        profile_model(model, model_name, device)

    frame_cache = getattr(args, "frame_cache", None)
    if frame_cache:
        logger.info(f"Frame cache: {frame_cache}")

    train_loader, class_to_idx = build_dataloader(
        video_root=args.video_root,
        skel_root=args.skel_root,
        split_file=args.train_split,
        model_type=model_name,
        split="train",
        batch_size=phys_bs,
        num_workers=args.num_workers,
        return_rgb=return_rgb,
        return_skel=return_skel,
        class_to_idx=None,
        frame_cache_root=frame_cache,
    )

    val_loader, _ = build_dataloader(
        video_root=args.video_root,
        skel_root=args.skel_root,
        split_file=args.val_split,
        model_type=model_name,
        split="val",
        batch_size=phys_bs,
        num_workers=args.num_workers,
        return_rgb=return_rgb,
        return_skel=return_skel,
        class_to_idx=class_to_idx,
        frame_cache_root=frame_cache,
    )

    logger.info(
        f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)} | "
        f"Classes: {len(class_to_idx)}"
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    if model_name == "r3d18":
        head_params = list(model.fc.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

        for p in backbone_params:
            p.requires_grad = False
        optimizer = Adam(head_params, lr=1e-2, weight_decay=1e-4)
        logger.info(f"Phase 1 (epochs 1-{args.warmup_epochs}): backbone FROZEN, head lr=1e-2")

    elif model_name == "swin_t":
        head_params = list(model.head.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

        for p in backbone_params:
            p.requires_grad = False
        optimizer = Adam(head_params, lr=1e-2, weight_decay=1e-4)
        logger.info(f"Phase 1 (epochs 1-{args.warmup_epochs}): backbone FROZEN, head lr=1e-2")

    else:
        backbone_params = None
        optimizer = Adam(
            model.parameters(),
            lr=1e-4,
            betas=(0.9, 0.999),
            weight_decay=1e-4,
        )

    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    scaler = GradScaler(device=device.type)

    use_amp = model_name in ("r3d18", "swin_t")
    if not use_amp:
        logger.info("AMP disabled for this model (float32 training)")

    best_val_loss = float("inf")
    checkpoint_dir = str(Path(args.checkpoint_dir) / model_name)
    start_epoch = 1

    if getattr(args, "resume", None):
        resume_path = Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"--resume checkpoint not found: {resume_path}")
        logger.info(f"Resuming from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)

        model.load_state_dict(ckpt["model_state_dict"])
        resumed_epoch = int(ckpt.get("epoch", 0))

        if backbone_params is not None and resumed_epoch > args.warmup_epochs:
            for p in backbone_params:
                p.requires_grad = True
            if model_name == "r3d18":
                head_params = list(model.fc.parameters())
            else:
                head_params = list(model.head.parameters())
            head_ids = {id(p) for p in head_params}
            backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
            optimizer = Adam([
                {"params": backbone_params, "lr": 1e-4},
                {"params": head_params,     "lr": 1e-3},
            ], betas=(0.9, 0.999), weight_decay=1e-4)
            scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
            logger.info("Rebuilt Phase 2 optimizer before loading state (resumed past warmup).")

        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
                logger.info("Optimizer state restored.")
            except ValueError as e:
                logger.warning(f"Could not restore optimizer state ({e}); continuing with fresh optimizer.")
        if "scheduler_state_dict" in ckpt:
            try:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
                logger.info("Scheduler state restored.")
            except Exception as e:
                logger.warning(f"Could not restore scheduler state ({e}); continuing with fresh scheduler.")
        if "scaler_state_dict" in ckpt and use_amp:
            try:
                scaler.load_state_dict(ckpt["scaler_state_dict"])
            except Exception:
                pass

        start_epoch = resumed_epoch + 1
        best_val_loss = float(ckpt.get("val_loss", best_val_loss))
        logger.info(
            f"Resumed at epoch {resumed_epoch} (best val loss so far: {best_val_loss:.4f}). "
            f"Will continue from epoch {start_epoch}."
        )

    history_path = Path(args.checkpoint_dir) / model_name / "history.jsonl"
    if not getattr(args, "resume", None) and history_path.exists():
        history_path.unlink()
    logger.info(f"Per-epoch history → {history_path}")

    logger.info(f"Starting training for up to {args.epochs} epochs …\n")
    for epoch in range(start_epoch, args.epochs + 1):
        if (epoch == args.warmup_epochs + 1 and backbone_params is not None and not backbone_params[0].requires_grad):
            for p in backbone_params:
                p.requires_grad = True
            if model_name == "r3d18":
                head_params = list(model.fc.parameters())
            else:
                head_params = list(model.head.parameters())
            head_ids = {id(p) for p in head_params}
            backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
            optimizer = Adam([
                {"params": backbone_params, "lr": 1e-4},
                {"params": head_params,     "lr": 1e-3},
            ], betas=(0.9, 0.999), weight_decay=1e-4)

            scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
            scaler = GradScaler(device=device.type)
            logger.info(f"Phase 2 (epoch {epoch}+): backbone UNFROZEN, backbone lr=1e-4, head lr=1e-3")

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            criterion=criterion,
            device=device,
            epoch=epoch,
            accum_steps=accum_steps,
            model_name=model_name,
            use_amp=use_amp,
        )

        val_loss, val_top1, val_top5 = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            model_name=model_name,
            use_amp=use_amp,
        )

        old_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]
        if current_lr < old_lr:
            logger.info(f"  ReduceLROnPlateau: lr reduced {old_lr:.2e} → {current_lr:.2e}")

        lr_strs = [f"{pg['lr']:.2e}" for pg in optimizer.param_groups]
        lr_display = lr_strs[0] if len(set(lr_strs)) == 1 else "/".join(lr_strs)

        logger.info(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Top-1: {val_top1 * 100:.2f}% | "
            f"Val Top-5: {val_top5 * 100:.2f}% | "
            f"LR: {lr_display}"
        )

        append_history(history_path, {
            "epoch":      epoch,
            "train_loss": float(train_loss),
            "val_loss":   float(val_loss),
            "val_top1":   float(val_top1),
            "val_top5":   float(val_top5),
            "lr":         [float(pg["lr"]) for pg in optimizer.param_groups],
            "model":      model_name,
            "seed":       getattr(args, "seed", None),
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                state={
                    "epoch": epoch,
                    "model_name": model_name,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": val_loss,
                    "val_top1": val_top1,
                    "val_top5": val_top5,
                    "class_to_idx": class_to_idx,
                },
                checkpoint_dir=checkpoint_dir,
                filename=f"best_{model_name}.pt",
            )

        if epoch % 5 == 0:
            save_checkpoint(
                state={
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                },
                checkpoint_dir=checkpoint_dir,
                filename=f"epoch_{epoch:02d}_{model_name}.pt",
            )

    logger.info(
        f"\nTraining complete. Best val loss: {best_val_loss:.4f} | "
        f"Checkpoint dir: {checkpoint_dir}"
    )


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train ASL Citizen ISLR models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--video_root",    required=True,  help="Root directory of raw videos.")
    parser.add_argument("--skel_root",     default=None,   help="Root directory of pre-extracted skeleton .npy files.")
    parser.add_argument("--frame_cache",   default=None,   help="Directory of .cache files from cache_frames.py.")
    parser.add_argument("--train_split",   required=True,  help="CSV file listing training samples.")
    parser.add_argument("--val_split",     required=True,  help="CSV file listing validation samples.")
    parser.add_argument(
        "--model", required=True,
        choices=["r3d18", "swin_t", "stgcn"],
        help="Model architecture to train.",
    )
    parser.add_argument("--epochs",       type=int, default=30,     help="Maximum training epochs.")
    parser.add_argument("--warmup_epochs", type=int, default=5,     help="Epochs to train head-only before unfreezing backbone (RGB models).")
    parser.add_argument("--num_workers",  type=int, default=4,      help="DataLoader worker count.")
    parser.add_argument("--checkpoint_dir", default="checkpoints",  help="Directory to save checkpoints.")
    parser.add_argument("--skip_profile", action="store_true",      help="Skip profiling before training.")
    parser.add_argument("--seed",         type=int, default=None,   help="Random seed for reproducibility. If None, training is non-deterministic.")
    parser.add_argument("--resume",       type=str, default=None,   help="Path to checkpoint .pt to resume from.")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
