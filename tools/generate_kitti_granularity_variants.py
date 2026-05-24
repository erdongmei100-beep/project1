from __future__ import annotations

import argparse
import csv
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    from tools.convert_kitti_road_to_yolo import (
        _build_name_map,
        _read_png_from_zip,
        extract_kitti_road_mask,
        mask_to_yolo_segments,
        parse_kitti_image_key,
        parse_kitti_road_gt_key,
    )
except ModuleNotFoundError:
    from convert_kitti_road_to_yolo import (
        _build_name_map,
        _read_png_from_zip,
        extract_kitti_road_mask,
        mask_to_yolo_segments,
        parse_kitti_image_key,
        parse_kitti_road_gt_key,
    )


@dataclass(frozen=True)
class VariantConfig:
    name: str
    epsilon_ratio: float
    min_area: float = 100.0
    class_id: int = 0


VARIANT_CONFIGS: dict[str, VariantConfig] = {
    "low_anchor": VariantConfig(name="low_anchor", epsilon_ratio=0.030),
    "mid_anchor": VariantConfig(name="mid_anchor", epsilon_ratio=0.010),
    "high_anchor": VariantConfig(name="high_anchor", epsilon_ratio=0.002),
}


@dataclass(frozen=True)
class VariantGenerationSummary:
    samples: int
    variants: tuple[str, ...]
    output_root: Path


def generate_variant_segments(mask: np.ndarray, config: VariantConfig) -> list[str]:
    return mask_to_yolo_segments(
        mask,
        class_id=config.class_id,
        min_area=config.min_area,
        epsilon_ratio=config.epsilon_ratio,
    )


def _count_points(segments: list[str]) -> int:
    total = 0
    for line in segments:
        parts = line.split()
        total += max(0, (len(parts) - 1) // 2)
    return total


def write_variant_dataset_files(output_root: Path, variant_name: str) -> None:
    variant_dir = output_root / variant_name
    (variant_dir / "images").mkdir(parents=True, exist_ok=True)
    (variant_dir / "labels").mkdir(parents=True, exist_ok=True)
    (variant_dir / "classes.txt").write_text("road_roi\n", encoding="utf-8")
    (variant_dir / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {variant_dir.as_posix()}",
                "train: images",
                "val: images",
                "test: images",
                "names:",
                "  0: road_roi",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _copy_image_once(source: Path, destination: Path, overwrite: bool) -> None:
    if destination.exists() and not overwrite:
        return
    shutil.copy2(source, destination)


def _write_preview(base_dataset: Path, output_root: Path, first_stem: str) -> None:
    image_path = base_dataset / "images" / f"{first_stem}.png"
    if not image_path.exists():
        return
    image = cv2.imread(str(image_path))
    if image is None:
        return
    h, w = image.shape[:2]
    panels: list[np.ndarray] = []
    colors = {
        "low_anchor": (0, 0, 255),
        "mid_anchor": (0, 255, 255),
        "high_anchor": (0, 255, 0),
    }
    for variant_name in VARIANT_CONFIGS:
        panel = image.copy()
        overlay = image.copy()
        label_path = output_root / variant_name / "labels" / f"{first_stem}.txt"
        color = colors.get(variant_name, (0, 255, 255))
        if label_path.exists():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                values = [float(v) for v in line.split()[1:]]
                points = np.array(
                    [[int(values[i] * (w - 1)), int(values[i + 1] * (h - 1))] for i in range(0, len(values), 2)],
                    dtype=np.int32,
                )
                cv2.fillPoly(overlay, [points], color)
                cv2.polylines(panel, [points], True, color, 2)
        panel = cv2.addWeighted(overlay, 0.30, panel, 0.70, 0)
        cv2.putText(panel, variant_name, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)
        panels.append(panel)

    if panels:
        preview = np.vstack(panels)
        cv2.imwrite(str(output_root / "reports" / f"preview_variants_{first_stem}.jpg"), preview)


def generate_kitti_granularity_variants(
    zip_path: Path,
    base_dataset: Path,
    output_root: Path,
    max_items: int | None = None,
    overwrite: bool = False,
) -> VariantGenerationSummary:
    zip_path = Path(zip_path)
    base_dataset = Path(base_dataset)
    output_root = Path(output_root)
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)
    if not (base_dataset / "images").exists():
        raise FileNotFoundError(base_dataset / "images")

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "reports").mkdir(parents=True, exist_ok=True)
    for variant_name in VARIANT_CONFIGS:
        write_variant_dataset_files(output_root, variant_name)

    stats_rows: list[dict[str, str | int | float]] = []
    samples = 0
    first_stem: str | None = None

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        image_names = [n for n in names if "/training/image_2/" in n and n.lower().endswith(".png")]
        gt_names = [n for n in names if "/training/gt_image_2/" in n and n.lower().endswith(".png")]
        image_map = _build_name_map(image_names, parse_kitti_image_key)
        gt_map = _build_name_map(gt_names, parse_kitti_road_gt_key)
        keys = sorted(set(image_map) & set(gt_map), key=lambda item: (item[0], item[1]))
        if max_items is not None:
            keys = keys[:max_items]

        for prefix, index in keys:
            stem = f"{prefix}_{index}"
            source_image = base_dataset / "images" / f"{stem}.png"
            if not source_image.exists():
                continue

            gt_rgb = _read_png_from_zip(zf, gt_map[(prefix, index)])
            mask = extract_kitti_road_mask(gt_rgb)
            if first_stem is None:
                first_stem = stem

            for variant_name, config in VARIANT_CONFIGS.items():
                variant_dir = output_root / variant_name
                image_output = variant_dir / "images" / f"{stem}.png"
                label_output = variant_dir / "labels" / f"{stem}.txt"
                _copy_image_once(source_image, image_output, overwrite=overwrite)

                if label_output.exists() and not overwrite:
                    segments = label_output.read_text(encoding="utf-8").splitlines()
                else:
                    segments = generate_variant_segments(mask, config)
                    label_output.write_text("\n".join(segments) + ("\n" if segments else ""), encoding="utf-8")

                stats_rows.append(
                    {
                        "image_id": stem,
                        "variant": variant_name,
                        "epsilon_ratio": config.epsilon_ratio,
                        "segments": len(segments),
                        "points": _count_points(segments),
                        "road_pixels": int(mask.sum()),
                    }
                )

            samples += 1

    stats_path = output_root / "reports" / "variant_stats.csv"
    with stats_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_id", "variant", "epsilon_ratio", "segments", "points", "road_pixels"],
        )
        writer.writeheader()
        writer.writerows(stats_rows)

    summary_path = output_root / "reports" / "variant_summary.txt"
    lines = [
        "KITTI granularity variant generation",
        f"zip_path: {zip_path}",
        f"base_dataset: {base_dataset}",
        f"output_root: {output_root}",
        f"samples: {samples}",
    ]
    for variant_name in VARIANT_CONFIGS:
        points = [int(row["points"]) for row in stats_rows if row["variant"] == variant_name]
        avg_points = sum(points) / len(points) if points else 0.0
        lines.append(f"{variant_name}: files={len(points)}, avg_points={avg_points:.2f}")
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    if first_stem is not None:
        _write_preview(base_dataset, output_root, first_stem)

    return VariantGenerationSummary(
        samples=samples,
        variants=tuple(VARIANT_CONFIGS.keys()),
        output_root=output_root,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate low/mid/high boundary granularity labels for KITTI Road.")
    parser.add_argument(
        "--zip",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo/raw/data_road.zip"),
        help="Path to KITTI data_road.zip.",
    )
    parser.add_argument(
        "--base-dataset",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo"),
        help="Converted KITTI master dataset root containing images/.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo/granularity_variants"),
        help="Output root for low_anchor/mid_anchor/high_anchor datasets.",
    )
    parser.add_argument("--max-items", type=int, default=None, help="Optional maximum sample count.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing variant files.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = generate_kitti_granularity_variants(
        zip_path=args.zip,
        base_dataset=args.base_dataset,
        output_root=args.output_root,
        max_items=args.max_items,
        overwrite=args.overwrite,
    )
    print(f"Generated {summary.samples} samples for variants: {', '.join(summary.variants)}")
    print(f"Output: {summary.output_root}")


if __name__ == "__main__":
    main()
