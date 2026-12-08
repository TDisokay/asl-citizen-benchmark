"""Regenerate Figures 1, 2, 3, 4 from per-epoch histories + test_results.json.

Reads training history and test results to output standardized plots for
loss, accuracy, the ST-GCN extended training trajectory, and the
accuracy-efficiency frontier.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt

# Consistent colors across all figures
COLOR = {
    "swin_t": "#7E4FAA",  # purple
    "r3d18":  "#3A6FB0",  # blue
    "stgcn":  "#2E7D3B",  # green
}

LABEL = {
    "swin_t": "Video Swin-T",
    "r3d18":  "R3D-18",
    "stgcn":  "ST-GCN",
}


def load_history(path: str) -> List[Dict]:
    """Reads a JSONL history file into a list of per-epoch dicts.

    Args:
        path: Path to the JSONL history file.

    Returns:
        List of dictionaries containing epoch metrics, sorted by epoch.
    """
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    # Sort by epoch, then by seed (so resume-extended runs come out in order)
    records.sort(key=lambda r: (r["epoch"], r.get("seed") or 0))
    return records


def _truncate_to_unified_horizon(recs: List[Dict], max_epoch: int = 30) -> List[Dict]:
    """Returns only the records up to max_epoch (inclusive).

    Used for Figs. 1 and 2 to keep the unified-protocol horizon comparable
    across models. ST-GCN's extended trajectory is shown separately in Fig. 3.
    """
    return [r for r in recs if r["epoch"] <= max_epoch]


def plot_loss(histories: Dict[str, List[Dict]], out_path: Path) -> None:
    """Generates and saves the training and validation loss plot (Fig. 1).

    Args:
        histories: Dictionary mapping model names to their history records.
        out_path: Destination path for the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    for key in ("swin_t", "r3d18", "stgcn"):
        if key not in histories:
            continue
        recs = _truncate_to_unified_horizon(histories[key], max_epoch=30)
        epochs     = [r["epoch"]      for r in recs]
        train_loss = [r["train_loss"] for r in recs]
        val_loss   = [r["val_loss"]   for r in recs]

        ax.plot(epochs, train_loss, color=COLOR[key], linestyle="-",
                marker="o", markersize=4, label=f"{LABEL[key]} train")
        ax.plot(epochs, val_loss,   color=COLOR[key], linestyle="--",
                marker="s", markersize=4, label=f"{LABEL[key]} val")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Fig. 1. Training and validation loss")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {out_path}")


def plot_accuracy(histories: Dict[str, List[Dict]], out_path: Path) -> None:
    """Generates and saves the validation top-1 accuracy plot (Fig. 2).

    Args:
        histories: Dictionary mapping model names to their history records.
        out_path: Destination path for the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    for key in ("swin_t", "r3d18", "stgcn"):
        if key not in histories:
            continue
        recs = _truncate_to_unified_horizon(histories[key], max_epoch=30)
        epochs = [r["epoch"] for r in recs]
        top1   = [r["val_top1"] * 100 for r in recs]

        ax.plot(epochs, top1, color=COLOR[key], marker="o",
                markersize=4, linewidth=1.5, label=LABEL[key])

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation top-1 accuracy (%)")
    ax.set_title("Fig. 2. Validation top-1 accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {out_path}")


def plot_stgcn_extended(stgcn_history: List[Dict], out_path: Path) -> None:
    """Generates and saves the ST-GCN extended training trajectory plot (Fig. 3).

    Two-panel figure: (a) training and validation loss with markers at the
    three ReduceLROnPlateau reductions (epochs 69, 75, 80); (b) validation
    top-1 accuracy with the best-checkpoint marker at epoch 76.

    Args:
        stgcn_history: List of dictionaries containing per-epoch ST-GCN metrics
            for epochs 1..80.
        out_path: Destination path for the saved PNG.
    """
    recs = sorted(stgcn_history, key=lambda r: r["epoch"])
    epochs     = [r["epoch"]      for r in recs]
    train_loss = [r["train_loss"] for r in recs]
    val_loss   = [r["val_loss"]   for r in recs]
    val_top1   = [r["val_top1"] * 100 for r in recs]

    lr_reduction_epochs = (69, 75, 80)
    best_epoch = 76

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(14, 5), dpi=150)

    # (a) loss curves
    ax_loss.plot(epochs, train_loss, color=COLOR["stgcn"], linestyle="-",
                 marker="o", markersize=3, label="ST-GCN train", linewidth=1.3)
    ax_loss.plot(epochs, val_loss, color=COLOR["stgcn"], linestyle="--",
                 marker="s", markersize=3, label="ST-GCN val", linewidth=1.3)
    for ep in lr_reduction_epochs:
        ax_loss.axvline(ep, color="gray", linestyle=":", linewidth=1, alpha=0.7)
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-entropy loss")
    ax_loss.set_title("(a) Training and validation loss")
    ax_loss.grid(True, alpha=0.3)
    ax_loss.legend(loc="upper right")

    # (b) accuracy curve with best-checkpoint marker
    ax_acc.plot(epochs, val_top1, color=COLOR["stgcn"], marker="o",
                markersize=3, linewidth=1.3, label="ST-GCN val top-1")
    if best_epoch in epochs:
        idx = epochs.index(best_epoch)
        ax_acc.scatter([best_epoch], [val_top1[idx]], color="red", s=120,
                       zorder=5, edgecolors="black", linewidths=0.5,
                       label=f"Best checkpoint (epoch {best_epoch})")
    for ep in lr_reduction_epochs:
        ax_acc.axvline(ep, color="gray", linestyle=":", linewidth=1, alpha=0.7)
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Validation top-1 accuracy (%)")
    ax_acc.set_title("(b) Validation top-1 accuracy")
    ax_acc.grid(True, alpha=0.3)
    ax_acc.legend(loc="lower right")

    fig.suptitle("Fig. 3. ST-GCN extended training trajectory (epochs 1–80)",
                 fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {out_path}")


def plot_scatter(test_results: List[Dict], out_path: Path) -> None:
    """Generates and saves the accuracy-efficiency frontier plot (Fig. 4).

    Args:
        test_results: List of dictionaries containing test metrics per model.
        out_path: Destination path for the saved PNG.
    """
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)

    markers = {"r3d18": "o", "swin_t": "s", "stgcn": "^"}
    for rec in test_results:
        m = rec["model"]
        ax.scatter(rec["gflops"], rec["top1"] * 100,
                   s=200, color=COLOR[m], marker=markers[m],
                   edgecolors="black", linewidths=0.5, zorder=3)
        ax.annotate(
            f"{LABEL[m]}\n{rec['gflops']:.1f} G | {rec['top1']*100:.1f}%",
            xy=(rec["gflops"], rec["top1"] * 100),
            xytext=(10, 10), textcoords="offset points",
            color=COLOR[m], fontsize=10,
        )

    ax.set_xscale("log")
    ax.set_xlabel("GFLOPs (log scale)")
    ax.set_ylabel("Test top-1 accuracy (%)")
    ax.set_title("Fig. 4. Accuracy–efficiency frontier")
    ax.grid(True, alpha=0.3, which="both")

    # Annotate the gap between ST-GCN and Swin-T
    stgcn = next((r for r in test_results if r["model"] == "stgcn"), None)
    swin  = next((r for r in test_results if r["model"] == "swin_t"), None)

    if stgcn and swin:
        ratio = swin["gflops"] / stgcn["gflops"]
        ax.annotate(
            f"{ratio:.1f}× fewer GFLOPs",
            xy=(stgcn["gflops"], 25),
            xytext=(swin["gflops"], 25),
            arrowprops=dict(arrowstyle="<->", color="gray"),
            fontsize=10, color="gray", style="italic",
            ha="center",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Wrote {out_path}")


def main() -> None:
    """Main execution block to orchestrate figure generation."""
    parser = argparse.ArgumentParser(description="Regenerate Figures 1, 2, 3, 4.")
    parser.add_argument("--r3d18_history",  default="checkpoints/r3d18/history.jsonl")
    parser.add_argument("--swin_history",   default="checkpoints/swin_t/history.jsonl")
    parser.add_argument("--stgcn_history",  default="checkpoints/stgcn/history.jsonl")
    parser.add_argument("--test_results",   default="results/test_results.json")
    parser.add_argument("--out_dir",        default="figures")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    histories: Dict[str, List[Dict]] = {}
    for key, path in [("r3d18", args.r3d18_history),
                      ("swin_t", args.swin_history),
                      ("stgcn", args.stgcn_history)]:
        p = Path(path)
        if p.exists():
            histories[key] = load_history(path)
            print(f"  Loaded {len(histories[key])} epochs from {path}")
        else:
            print(f"  SKIP (not found): {path}")

    if histories:
        plot_loss(histories,     out_dir / "figure1_loss.png")
        plot_accuracy(histories, out_dir / "figure2_accuracy.png")

    if "stgcn" in histories:
        plot_stgcn_extended(histories["stgcn"], out_dir / "figure3_stgcn_extended.png")
    else:
        print(f"  SKIP figure 3 (ST-GCN history not loaded)")

    tr_path = Path(args.test_results)
    if tr_path.exists():
        with open(tr_path) as f:
            test_results = json.load(f)
        plot_scatter(test_results, out_dir / "figure4_scatter.png")
    else:
        print(f"  SKIP figure 4 (test_results not found): {tr_path}")


if __name__ == "__main__":
    main()
