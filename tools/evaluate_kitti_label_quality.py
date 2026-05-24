from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    from tools.evaluate_kitti_granularity import boundary_iou, hd95, mask_iou, yolo_segments_to_mask
except ModuleNotFoundError:
    from evaluate_kitti_granularity import boundary_iou, hd95, mask_iou, yolo_segments_to_mask


VARIANTS = ("low_anchor", "mid_anchor", "high_anchor")


@dataclass(frozen=True)
class LabelQuality:
    points: int
    mask_iou: float
    boundary_iou: float
    hd95: float


@dataclass(frozen=True)
class LabelQualitySummary:
    variant: str
    samples: int
    avg_points: float
    avg_mask_iou: float
    avg_boundary_iou: float
    avg_hd95: float


def count_yolo_points(lines: list[str]) -> int:
    points = 0
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 7:
            points += (len(parts) - 1) // 2
    return points


def evaluate_label_pair(master_mask: np.ndarray, variant_mask: np.ndarray, point_count: int) -> LabelQuality:
    return LabelQuality(
        points=point_count,
        mask_iou=mask_iou(variant_mask, master_mask),
        boundary_iou=boundary_iou(variant_mask, master_mask),
        hd95=hd95(variant_mask, master_mask),
    )


def _read_mask_from_label(label_path: Path, image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"failed to read image: {image_path}")
    height, width = image.shape[:2]
    lines = label_path.read_text(encoding="utf-8").splitlines()
    return yolo_segments_to_mask(lines, height=height, width=width)


def evaluate_variant_labels(master_dataset: Path, variants_root: Path, variant: str) -> tuple[list[dict], LabelQualitySummary]:
    master_dataset = Path(master_dataset)
    variants_root = Path(variants_root)
    variant_label_dir = variants_root / variant / "labels"
    image_paths = sorted((master_dataset / "images").glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(master_dataset / "images")

    rows: list[dict] = []
    for image_path in image_paths:
        master_label = master_dataset / "labels" / f"{image_path.stem}.txt"
        variant_label = variant_label_dir / f"{image_path.stem}.txt"
        master_mask = _read_mask_from_label(master_label, image_path)
        variant_lines = variant_label.read_text(encoding="utf-8").splitlines()
        variant_mask = yolo_segments_to_mask(variant_lines, height=master_mask.shape[0], width=master_mask.shape[1])
        quality = evaluate_label_pair(master_mask, variant_mask, point_count=count_yolo_points(variant_lines))
        rows.append(
            {
                "variant": variant,
                "image_id": image_path.stem,
                "points": quality.points,
                "mask_iou": quality.mask_iou,
                "boundary_iou": quality.boundary_iou,
                "hd95": quality.hd95,
            }
        )

    def avg(key: str) -> float:
        values = [float(row[key]) for row in rows]
        return sum(values) / len(values)

    summary = LabelQualitySummary(
        variant=variant,
        samples=len(rows),
        avg_points=avg("points"),
        avg_mask_iou=avg("mask_iou"),
        avg_boundary_iou=avg("boundary_iou"),
        avg_hd95=avg("hd95"),
    )
    return rows, summary


def write_outputs(rows: list[dict], summaries: list[LabelQualitySummary], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / "label_quality_details.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "image_id", "points", "mask_iou", "boundary_iou", "hd95"])
        writer.writeheader()
        writer.writerows(rows)

    summary_path = output_dir / "label_quality_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["variant", "samples", "avg_points", "avg_mask_iou", "avg_boundary_iou", "avg_hd95"],
        )
        writer.writeheader()
        for item in summaries:
            writer.writerow(
                {
                    "variant": item.variant,
                    "samples": item.samples,
                    "avg_points": item.avg_points,
                    "avg_mask_iou": item.avg_mask_iou,
                    "avg_boundary_iou": item.avg_boundary_iou,
                    "avg_hd95": item.avg_hd95,
                }
            )

    md_path = output_dir / "label_quality_summary.md"
    lines = [
        "# KITTI Label Variant Quality",
        "",
        "| variant | samples | avg points | Mask IoU to master | Boundary IoU to master | HD95 to master |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summaries:
        lines.append(
            f"| {item.variant} | {item.samples} | {item.avg_points:.2f} | "
            f"{item.avg_mask_iou:.4f} | {item.avg_boundary_iou:.4f} | {item.avg_hd95:.2f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate KITTI low/mid/high label quality against master masks.")
    parser.add_argument(
        "--master-dataset",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo"),
    )
    parser.add_argument(
        "--variants-root",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo/granularity_variants"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/推论实验设计/results/kitti_granularity_seed20260515/label_quality"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    all_rows: list[dict] = []
    summaries: list[LabelQualitySummary] = []
    for variant in VARIANTS:
        rows, summary = evaluate_variant_labels(args.master_dataset, args.variants_root, variant)
        all_rows.extend(rows)
        summaries.append(summary)
    write_outputs(all_rows, summaries, args.output_dir)
    print(f"Label quality evaluation complete: {args.output_dir}")
    for item in summaries:
        print(
            f"{item.variant}: avg_points={item.avg_points:.2f}, "
            f"mask_iou={item.avg_mask_iou:.4f}, boundary_iou={item.avg_boundary_iou:.4f}, hd95={item.avg_hd95:.2f}"
        )


if __name__ == "__main__":
    main()
