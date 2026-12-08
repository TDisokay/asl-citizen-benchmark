"""Final Evaluation on the ASL Citizen Test Split.

Loads each model's best checkpoint, runs inference on the test split,
and reports Top-1 accuracy, Top-5 accuracy, GFLOPs, inference latency,
and the Performance-to-Computation Ratio for Tables III and IV.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from torch.amp import autocast
from tqdm import tqdm

from .dataset import build_dataloader, NUM_CLASSES
from .models import get_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# Which modalities each model uses
MODEL_MODALITIES: Dict[str, Tuple[bool, bool]] = {
    "r3d18":  (True,  False),
    "swin_t": (True,  False),
    "stgcn":  (False, True),
}

# Batch size for evaluation (no gradient accumulation needed)
EVAL_BATCH_SIZE: Dict[str, int] = {
    "r3d18":  16,
    "swin_t": 8,
    "stgcn":  32,
}


def measure_efficiency(
    model: nn.Module,
    model_name: str,
    device: torch.device,
    warmup_runs: int = 10,
    timed_runs: int = 100,
) -> Dict[str, float]:
    """Measures model GFLOPs and inference latency (Table IV).

    Args:
        model: The PyTorch model to evaluate.
        model_name: The architecture identifier.
        device: The compute device.
        warmup_runs: Number of forward passes to run before starting the timer.
        timed_runs: Number of forward passes to average for latency calculation.

    Returns:
        Dictionary containing parameter count (M), GFLOPs, and latency (ms).
    """
    model.eval()

    if model_name in ("r3d18", "swin_t"):
        h = 112 if model_name == "r3d18" else 224
        dummy = torch.randn(1, 3, 32, h, h, device=device)
    else:
        dummy = torch.randn(1, 3, 64, 75, device=device)

    params_M = sum(p.numel() for p in model.parameters()) / 1e6

    gflops = float("nan")
    try:
        # Inline import allows graceful degradation if the optional
        # fvcore profiling library is missing.
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, dummy)
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        gflops = flops.total() / 1e9
    except ImportError:
        logger.warning("fvcore not installed — skipping GFLOPs. pip install fvcore")
    except Exception as exc:
        logger.warning(f"fvcore FLOPs estimation failed: {exc}")

    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(timed_runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

    latency_ms = elapsed_ms / timed_runs

    return {
        "params_M": round(params_M, 2),
        "gflops": round(gflops, 3) if gflops == gflops else gflops,
        "latency_ms": round(latency_ms, 2),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    model_name: str,
    use_amp: bool = True,
) -> Dict[str, float]:
    """Runs inference on the full test split.

    Args:
        model: The model to evaluate.
        loader: DataLoader containing the test split.
        device: The compute device.
        model_name: The architecture identifier.
        use_amp: Whether to use Automatic Mixed Precision.

    Returns:
        Dictionary containing top1 accuracy, top5 accuracy, loss, and sample count.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    total_loss    = 0.0
    correct_top1  = 0
    correct_top5  = 0
    total_samples = 0

    pbar = tqdm(loader, desc=f"[{model_name}] Test", unit="batch", dynamic_ncols=True)

    for batch in pbar:
        if model_name in ("r3d18", "swin_t"):
            inputs = batch["rgb"].to(device, non_blocking=True)
        else:
            inputs = batch["skeleton"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(inputs)
            loss   = criterion(logits, labels)

        total_loss += loss.item() * labels.size(0)

        preds = logits.argmax(dim=1)
        correct_top1 += (preds == labels).sum().item()

        _, top5_preds = logits.topk(5, dim=1, largest=True, sorted=True)
        correct_top5 += (top5_preds == labels.unsqueeze(1)).any(dim=1).sum().item()

        total_samples += labels.size(0)

        top1_pct = 100.0 * correct_top1 / total_samples
        top5_pct = 100.0 * correct_top5 / total_samples
        pbar.set_postfix(top1=f"{top1_pct:.2f}%", top5=f"{top5_pct:.2f}%")

    pbar.close()

    return {
        "top1": correct_top1 / max(total_samples, 1),
        "top5": correct_top5 / max(total_samples, 1),
        "loss": total_loss / max(total_samples, 1),
        "num_samples": total_samples,
    }


def print_report(results: List[Dict]) -> None:
    """Prints Tables III and IV to stdout.

    Args:
        results: List of dictionaries containing evaluation metrics per model.
    """
    print("\n" + "═" * 90)
    print("  TABLE III — Recognition Accuracy on ASL Citizen Test Split")
    print("═" * 90)
    print(f"  {'Model':<12} {'Type':<12} {'Top-1 (%)':<12} {'Top-5 (%)':<12} {'Test Loss':<12} {'Samples':<10}")
    print("─" * 90)
    for r in results:
        modality = "Skeleton" if r["model"] == "stgcn" else "RGB"
        print(
            f"  {r['model']:<12} {modality:<12} "
            f"{r['top1']*100:>8.2f}%   {r['top5']*100:>8.2f}%   "
            f"{r['loss']:>8.4f}     {r['num_samples']:<10}"
        )

    print("\n" + "═" * 90)
    print("  TABLE IV — Efficiency Comparison (Measured on Target Hardware)")
    print("═" * 90)
    print(
        f"  {'Model':<12} {'Params (M)':<12} {'GFLOPs':<10} "
        f"{'Latency (ms)':<15} {'Top-1 (%)':<12} {'Ratio (Acc/GFLOPs)':<20}"
    )
    print("─" * 90)
    for r in results:
        gflops = r.get("gflops", float("nan"))
        ratio = (r["top1"] * 100 / gflops) if gflops == gflops and gflops > 0 else float("nan")
        gflops_str = f"{gflops:.3f}" if gflops == gflops else "N/A"
        ratio_str  = f"{ratio:.3f}" if ratio == ratio else "N/A"
        print(
            f"  {r['model']:<12} {r.get('params_M', 'N/A'):<12} {gflops_str:<10} "
            f"{r.get('latency_ms', 'N/A'):<15} {r['top1']*100:>8.2f}%    {ratio_str:<20}"
        )
    print("═" * 90 + "\n")


def main(args: argparse.Namespace) -> None:
    """Main execution pipeline for model evaluation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    if device.type == "cuda":
        logger.info(
            f"GPU: {torch.cuda.get_device_name(0)} — "
            f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB VRAM"
        )

    all_results: List[Dict] = []

    for model_name, ckpt_path in zip(args.model, args.checkpoint):
        logger.info(f"\n{'─'*60}")
        logger.info(f"Evaluating: {model_name}  ←  {ckpt_path}")
        logger.info(f"{'─'*60}")

        model = get_model(model_name, num_classes=NUM_CLASSES)
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(device)
        model.eval()

        ckpt_epoch = checkpoint.get("epoch", "?")
        ckpt_val_top1 = checkpoint.get("val_top1", None)
        logger.info(
            f"Loaded checkpoint from epoch {ckpt_epoch}"
            + (f" (val top-1: {ckpt_val_top1*100:.2f}%)" if ckpt_val_top1 else "")
        )

        class_to_idx = checkpoint.get("class_to_idx", None)
        if class_to_idx is None:
            ctoi_path = Path(args.video_root).parent / "class_to_idx.json"
            if ctoi_path.exists():
                with open(ctoi_path) as f:
                    class_to_idx = json.load(f)
                logger.info(f"Loaded class_to_idx from {ctoi_path}")
            else:
                logger.warning(
                    "No class_to_idx in checkpoint or on disk — "
                    "building from test split (labels may mismatch!)"
                )

        return_rgb, return_skel = MODEL_MODALITIES[model_name]
        frame_cache = getattr(args, "frame_cache", None)

        test_loader, class_to_idx = build_dataloader(
            video_root=args.video_root,
            skel_root=args.skel_root,
            split_file=args.test_split,
            model_type=model_name,
            split="test",
            batch_size=EVAL_BATCH_SIZE[model_name],
            num_workers=args.num_workers,
            return_rgb=return_rgb,
            return_skel=return_skel,
            class_to_idx=class_to_idx,
            frame_cache_root=frame_cache,
        )
        logger.info(f"Test samples: {len(test_loader.dataset):,}")

        use_amp = model_name in ("r3d18", "swin_t")
        efficiency = measure_efficiency(model, model_name, device)
        logger.info(
            f"Params: {efficiency['params_M']:.2f}M | "
            f"GFLOPs: {efficiency['gflops']} | "
            f"Latency: {efficiency['latency_ms']:.2f} ms"
        )

        metrics = evaluate(model, test_loader, device, model_name, use_amp=use_amp)
        logger.info(
            f"Test Top-1: {metrics['top1']*100:.2f}% | "
            f"Test Top-5: {metrics['top5']*100:.2f}% | "
            f"Test Loss: {metrics['loss']:.4f}"
        )

        result = {"model": model_name, **metrics, **efficiency}
        all_results.append(result)

        del model
        torch.cuda.empty_cache()

    print_report(all_results)

    out_path = Path(args.out_dir) / "test_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Results saved → {out_path}")


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate ASL Citizen ISLR models on the test split.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model", nargs="+", required=True,
        choices=["r3d18", "swin_t", "stgcn"],
        help="Model architecture(s) to evaluate.",
    )
    parser.add_argument(
        "--checkpoint", nargs="+", required=True,
        help="Path(s) to best checkpoint file(s), one per model.",
    )
    parser.add_argument("--video_root",  required=True, help="Root directory of raw videos.")
    parser.add_argument("--skel_root",   default=None,  help="Root directory of skeleton .npy files.")
    parser.add_argument("--test_split",  required=True, help="Path to test.csv.")
    parser.add_argument("--frame_cache", default=None,  help="Directory of .cache files from cache_frames.py.")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader worker count.")
    parser.add_argument("--out_dir",     default="results", help="Directory to save test_results.json.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if len(args.model) != len(args.checkpoint):
        print("ERROR: Number of --model and --checkpoint arguments must match.", file=sys.stderr)
        sys.exit(1)
    main(args)
