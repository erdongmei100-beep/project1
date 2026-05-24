from __future__ import annotations

import argparse
import csv
import random
import shutil
from dataclasses import dataclass
from pathlib import Path


DEFAULT_VARIANTS = ("low_anchor", "mid_anchor", "high_anchor")


@dataclass(frozen=True)
class BuildSummary:
    output_root: Path
    train_count: int
    val_count: int
    test_count: int


def build_split(
    stems: list[str],
    train_count: int = 200,
    val_count: int = 40,
    seed: int = 20260515,
) -> dict[str, str]:
    if train_count < 0 or val_count < 0:
        raise ValueError("train_count and val_count must be non-negative")
    if train_count + val_count > len(stems):
        raise ValueError("train_count + val_count cannot exceed sample count")

    shuffled = sorted(stems)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    split_map: dict[str, str] = {}
    for idx, stem in enumerate(shuffled):
        if idx < train_count:
            split_map[stem] = "train"
        elif idx < train_count + val_count:
            split_map[stem] = "val"
        else:
            split_map[stem] = "test"
    return split_map


def _copy(src: Path, dst: Path, overwrite: bool) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists() and not overwrite:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _write_dataset_files(output_dataset: Path, variant_name: str) -> None:
    (output_dataset / "classes.txt").write_text("road_roi\n", encoding="utf-8")
    (output_dataset / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {output_dataset.resolve().as_posix()}",
                "train: images/train",
                "val: images/val",
                "test: images/test",
                "names:",
                "  0: road_roi",
                f"# train_labels: {variant_name}",
                "# val_test_labels: official KITTI road master labels converted to YOLO polygons",
                "",
            ]
        ),
        encoding="utf-8",
    )


def copy_split_dataset(
    master_dataset: Path,
    variant_labels: Path,
    output_dataset: Path,
    split_map: dict[str, str],
    variant_name: str,
    overwrite: bool = False,
) -> None:
    master_dataset = Path(master_dataset)
    variant_labels = Path(variant_labels)
    output_dataset = Path(output_dataset)

    for split in ("train", "val", "test"):
        (output_dataset / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dataset / "labels" / split).mkdir(parents=True, exist_ok=True)

    for stem, split in sorted(split_map.items()):
        image_src = master_dataset / "images" / f"{stem}.png"
        label_src = variant_labels / f"{stem}.txt" if split == "train" else master_dataset / "labels" / f"{stem}.txt"
        _copy(image_src, output_dataset / "images" / split / f"{stem}.png", overwrite=overwrite)
        _copy(label_src, output_dataset / "labels" / split / f"{stem}.txt", overwrite=overwrite)

    _write_dataset_files(output_dataset, variant_name)


def _write_manifest(output_root: Path, split_map: dict[str, str]) -> None:
    reports_dir = output_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = reports_dir / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "split"])
        writer.writeheader()
        for stem, split in sorted(split_map.items()):
            writer.writerow({"image_id": stem, "split": split})


def build_kitti_granularity_trainsets(
    master_dataset: Path,
    variants_root: Path,
    output_root: Path,
    variants: tuple[str, ...] = DEFAULT_VARIANTS,
    train_count: int = 200,
    val_count: int = 40,
    seed: int = 20260515,
    overwrite: bool = False,
) -> BuildSummary:
    master_dataset = Path(master_dataset)
    variants_root = Path(variants_root)
    output_root = Path(output_root)

    stems = sorted(path.stem for path in (master_dataset / "images").glob("*.png"))
    if not stems:
        raise FileNotFoundError(f"no images found under {master_dataset / 'images'}")
    split_map = build_split(stems, train_count=train_count, val_count=val_count, seed=seed)

    output_root.mkdir(parents=True, exist_ok=True)
    _write_manifest(output_root, split_map)

    for variant in variants:
        copy_split_dataset(
            master_dataset=master_dataset,
            variant_labels=variants_root / variant / "labels",
            output_dataset=output_root / variant,
            split_map=split_map,
            variant_name=variant,
            overwrite=overwrite,
        )

    counts = {split: sum(1 for value in split_map.values() if value == split) for split in ("train", "val", "test")}
    summary_path = output_root / "reports" / "split_summary.txt"
    summary_path.write_text(
        "\n".join(
            [
                "KITTI granularity train/val/test split",
                f"master_dataset: {master_dataset}",
                f"variants_root: {variants_root}",
                f"output_root: {output_root}",
                f"seed: {seed}",
                f"train: {counts['train']}",
                f"val: {counts['val']}",
                f"test: {counts['test']}",
                "train labels: variant-specific low/mid/high labels",
                "val/test labels: official KITTI road master labels converted to YOLO polygons",
                "",
            ]
        ),
        encoding="utf-8",
    )

    return BuildSummary(
        output_root=output_root,
        train_count=counts["train"],
        val_count=counts["val"],
        test_count=counts["test"],
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build fixed train/val/test datasets for KITTI granularity experiments.")
    parser.add_argument(
        "--master-dataset",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo"),
        help="KITTI master YOLO dataset root.",
    )
    parser.add_argument(
        "--variants-root",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo/granularity_variants"),
        help="Root containing low_anchor/mid_anchor/high_anchor labels.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo/experiment_trainsets"),
        help="Output root for split trainsets.",
    )
    parser.add_argument("--train-count", type=int, default=200)
    parser.add_argument("--val-count", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20260515)
    parser.add_argument(
        "--variants",
        type=str,
        default=",".join(DEFAULT_VARIANTS),
        help="Comma-separated variant directory names under variants-root.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build_kitti_granularity_trainsets(
        master_dataset=args.master_dataset,
        variants_root=args.variants_root,
        output_root=args.output_root,
        variants=tuple(part.strip() for part in args.variants.split(",") if part.strip()),
        train_count=args.train_count,
        val_count=args.val_count,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(
        f"Built KITTI granularity trainsets at {summary.output_root} "
        f"(train={summary.train_count}, val={summary.val_count}, test={summary.test_count})"
    )


if __name__ == "__main__":
    main()
