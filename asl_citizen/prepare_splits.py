"""ASL Citizen Split Validator & Class Map Generator.

Reads the three official split CSVs (train / val / test), validates them
against the video directory, builds a canonical gloss -> integer mapping
(sorted alphabetically from the train set), and saves it as
`class_to_idx.json` so all downstream scripts share identical label IDs.

Also prints a compact dataset diagnostics report.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


def load_split(csv_path: str) -> pd.DataFrame:
    """Loads a dataset split CSV and validates its required columns.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        A pandas DataFrame containing the split data.

    Raises:
        ValueError: If required columns are missing.
    """
    df = pd.read_csv(csv_path)
    required_cols = {"Participant ID", "Video file", "Gloss", "ASL-LEX Code"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"'{csv_path}' is missing expected columns: {missing}\n"
            f"  Found: {list(df.columns)}"
        )
    df["Video file"] = df["Video file"].str.strip()
    df["Gloss"]      = df["Gloss"].str.strip()
    return df


def check_files_on_disk(
    df: pd.DataFrame,
    root: Path,
    column: str = "Video file",
    ext_override: Optional[str] = None,
) -> Tuple[int, int, List[str]]:
    """Checks if files listed in a DataFrame exist on disk.

    Args:
        df: DataFrame containing the filenames.
        root: Base directory to check against.
        column: Column name containing the filenames.
        ext_override: Optional extension to append/replace on the filenames.

    Returns:
        Tuple of (found_count, missing_count, list_of_missing_stems).
    """
    found = 0
    missing = 0
    missing_list: List[str] = []

    for fname in df[column]:
        if ext_override:
            fname = Path(fname).stem + ext_override
        if (root / fname).exists():
            found += 1
        else:
            missing += 1
            missing_list.append(fname)

    return found, missing, missing_list


def print_report(
    splits: Dict[str, pd.DataFrame],
    video_root: Optional[Path],
    skel_root: Optional[Path],
) -> None:
    """Prints a diagnostics report of the dataset splits to the terminal.

    Args:
        splits: Dictionary mapping split names ('train', 'val', 'test') to DataFrames.
        video_root: Optional path to raw videos for existence checks.
        skel_root: Optional path to skeleton data for existence checks.
    """
    print("\n" + "=" * 66)
    print("  ASL Citizen Dataset - Split Diagnostics")
    print("=" * 66)

    all_glosses = sorted(set().union(*[set(df["Gloss"]) for df in splits.values()]))
    train_glosses = set(splits["train"]["Gloss"])

    for name, df in splits.items():
        glosses     = set(df["Gloss"])
        signers     = set(df["Participant ID"])
        oov_glosses = glosses - train_glosses if name != "train" else set()

        print(f"\n  [{name.upper()}]")
        print(f"    Samples          : {len(df):>7,}")
        print(f"    Unique glosses   : {len(glosses):>7,}")
        print(f"    Unique signers   : {len(signers):>7,}")
        if oov_glosses:
            print(f"    WARNING: OOV glosses (not in train): {len(oov_glosses)}")
        else:
            print(f"    OOV glosses      : 0  OK")

        counts = df["Gloss"].value_counts()
        print(f"    Samples/class    :  min={counts.min()}  "
              f"max={counts.max()}  mean={counts.mean():.1f}  "
              f"median={counts.median():.0f}")

        if video_root and video_root.exists():
            vf, vm, _ = check_files_on_disk(df, video_root, "Video file")
            status = "OK" if vm == 0 else f"WARNING: {vm} missing"
            print(f"    Videos on disk   : {vf:>7,} found  {status}")
        else:
            print(f"    Videos on disk   : (video_root not provided / not found)")

        if skel_root and skel_root.exists():
            sf, sm, _ = check_files_on_disk(df, skel_root, "Video file", ext_override=".npy")
            status = "OK" if sm == 0 else f"WARNING: {sm} missing"
            print(f"    Skeletons on disk: {sf:>7,} found  {status}")
        else:
            print(f"    Skeletons on disk: (skel_root not provided / not found)")

    print(f"\n  Signer overlap between splits:")
    split_names = list(splits.keys())
    for i, a in enumerate(split_names):
        for b in split_names[i+1:]:
            overlap = set(splits[a]["Participant ID"]) & set(splits[b]["Participant ID"])
            flag    = "WARNING: OVERLAP" if overlap else "OK disjoint"
            print(f"    {a} & {b} : {len(overlap)} signers - {flag}")

    print(f"\n  Total unique classes (union): {len(all_glosses):,}")
    print("=" * 66 + "\n")


def build_class_to_idx(train_df: pd.DataFrame) -> Dict[str, int]:
    """Builds a sorted gloss-to-integer mapping from the training split.

    Args:
        train_df: The training split DataFrame.

    Returns:
        Dictionary mapping gloss strings to integer IDs.
    """
    glosses = sorted(train_df["Gloss"].unique())
    return {g: i for i, g in enumerate(glosses)}


def main(args: argparse.Namespace) -> None:
    """Main execution pipeline for split validation and class map generation."""
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading CSVs ...")
    try:
        train_df = load_split(args.train_csv)
        val_df   = load_split(args.val_csv)
        test_df  = load_split(args.test_csv)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    splits = {"train": train_df, "val": val_df, "test": test_df}

    video_root = Path(args.video_root) if args.video_root else None
    skel_root  = Path(args.skel_root)  if args.skel_root  else None
    print_report(splits, video_root, skel_root)

    class_to_idx = build_class_to_idx(train_df)
    out_path = out_dir / "class_to_idx.json"
    with open(out_path, "w") as f:
        json.dump(class_to_idx, f, indent=2)
    print(f"  class_to_idx.json saved -> {out_path}")
    print(f"  Total classes: {len(class_to_idx)} (sorted alphabetically from train)\n")

    if video_root and video_root.exists():
        for name, df in splits.items():
            _, vm, missing_list = check_files_on_disk(df, video_root, "Video file")
            if vm > 0:
                manifest = out_dir / f"missing_videos_{name}.txt"
                manifest.write_text("\n".join(missing_list))
                print(f"  WARNING: Missing video manifest -> {manifest}  ({vm} files)")


def parse_args() -> argparse.Namespace:
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Validate ASL Citizen splits and build class_to_idx.json.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--train_csv",   required=True,  help="Path to train.csv")
    parser.add_argument("--val_csv",     required=True,  help="Path to val.csv")
    parser.add_argument("--test_csv",    required=True,  help="Path to test.csv")
    parser.add_argument("--video_root",  default=None,   help="Root directory of raw videos (for file existence checks).")
    parser.add_argument("--skel_root",   default=None,   help="Root directory of skeleton .npy files (for file existence checks).")
    parser.add_argument("--out_dir",     default="splits", help="Output directory for class_to_idx.json.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    main(args)
