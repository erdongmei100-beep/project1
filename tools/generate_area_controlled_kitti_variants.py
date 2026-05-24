from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    from tools.convert_kitti_road_to_yolo import mask_to_yolo_segments
    from tools.evaluate_kitti_granularity import boundary_iou, hd95, mask_iou, yolo_segments_to_mask
except ModuleNotFoundError:
    from convert_kitti_road_to_yolo import mask_to_yolo_segments
    from evaluate_kitti_granularity import boundary_iou, hd95, mask_iou, yolo_segments_to_mask


AREA_VARIANTS = ("area_low_anchor", "area_mid_anchor", "area_high_anchor")


@dataclass(frozen=True)
class AreaControlConfig:
    target_min_iou: float = 0.96
    target_max_iou: float = 0.99
    epsilon_ratios: tuple[float, ...] = field(
        default_factory=lambda: (
            0.0005,
            0.001,
            0.0015,
            0.002,
            0.003,
            0.004,
            0.005,
            0.006,
            0.008,
            0.010,
            0.012,
            0.015,
            0.018,
            0.020,
            0.025,
            0.030,
        )
    )
    min_area: float = 100.0


@dataclass(frozen=True)
class AreaControlledSummary:
    samples: int
    output_root: Path


def _count_points(segments: list[str]) -> int:
    return sum(max(0, (len(line.split()) - 1) // 2) for line in segments)


def _segments_to_mask(segments: list[str], shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    return yolo_segments_to_mask(segments, height=height, width=width)


def build_area_controlled_candidates(mask: np.ndarray, config: AreaControlConfig) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for epsilon_ratio in config.epsilon_ratios:
        segments = mask_to_yolo_segments(mask, class_id=0, min_area=config.min_area, epsilon_ratio=epsilon_ratio)
        if not segments:
            continue
        variant_mask = _segments_to_mask(segments, mask.shape)
        iou = mask_iou(variant_mask, mask)
        if config.target_min_iou <= iou <= config.target_max_iou:
            candidates.append(
                {
                    "epsilon_ratio": epsilon_ratio,
                    "segments": segments,
                    "points": _count_points(segments),
                    "mask_iou": iou,
                    "boundary_iou": boundary_iou(variant_mask, mask),
                    "hd95": hd95(variant_mask, mask),
                }
            )
    return sorted(candidates, key=lambda item: (item["points"], item["epsilon_ratio"]))


def _fallback_candidates(mask: np.ndarray, config: AreaControlConfig) -> list[dict[str, Any]]:
    all_candidates: list[dict[str, Any]] = []
    for epsilon_ratio in config.epsilon_ratios:
        segments = mask_to_yolo_segments(mask, class_id=0, min_area=config.min_area, epsilon_ratio=epsilon_ratio)
        if not segments:
            continue
        variant_mask = _segments_to_mask(segments, mask.shape)
        iou = mask_iou(variant_mask, mask)
        all_candidates.append(
            {
                "epsilon_ratio": epsilon_ratio,
                "segments": segments,
                "points": _count_points(segments),
                "mask_iou": iou,
                "boundary_iou": boundary_iou(variant_mask, mask),
                "hd95": hd95(variant_mask, mask),
            }
        )
    target = (config.target_min_iou + config.target_max_iou) / 2.0
    return sorted(all_candidates, key=lambda item: (abs(item["mask_iou"] - target), item["points"]))[:3]


def _boundary_quality_key(item: dict[str, Any]) -> tuple[float, float, float, float]:
    return (
        float(item["boundary_iou"]),
        -float(item["hd95"]),
        float(item["mask_iou"]),
        -float(item["epsilon_ratio"]),
    )


def select_area_controlled_variants(
    candidates: list[dict[str, Any]],
    config: AreaControlConfig,
    mask: np.ndarray | None = None,
) -> dict[str, dict[str, Any]]:
    usable = [c for c in candidates if config.target_min_iou <= float(c["mask_iou"]) <= config.target_max_iou]
    if len(usable) < 3 and mask is not None:
        usable = _fallback_candidates(mask, config)
    if not usable:
        raise ValueError("no area-controlled candidates available")

    by_quality = sorted(usable, key=_boundary_quality_key)
    low = by_quality[0]
    high = by_quality[-1]
    mid = by_quality[len(by_quality) // 2]
    return {
        "area_low_anchor": low,
        "area_mid_anchor": mid,
        "area_high_anchor": high,
    }


def _read_master_mask(master_label: Path, image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"failed to read image: {image_path}")
    height, width = image.shape[:2]
    lines = master_label.read_text(encoding="utf-8").splitlines()
    return yolo_segments_to_mask(lines, height=height, width=width)


def _write_dataset_files(output_root: Path, variant: str) -> None:
    dataset = output_root / variant
    (dataset / "images").mkdir(parents=True, exist_ok=True)
    (dataset / "labels").mkdir(parents=True, exist_ok=True)
    (dataset / "classes.txt").write_text("road_roi\n", encoding="utf-8")
    (dataset / "data.yaml").write_text(
        "\n".join(
            [
                f"path: {dataset.resolve().as_posix()}",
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


def _write_preview(master_dataset: Path, output_root: Path, first_stem: str) -> None:
    image_path = master_dataset / "images" / f"{first_stem}.png"
    image = cv2.imread(str(image_path))
    if image is None:
        return
    h, w = image.shape[:2]
    colors = {
        "area_low_anchor": (0, 0, 255),
        "area_mid_anchor": (0, 255, 255),
        "area_high_anchor": (0, 255, 0),
    }
    panels: list[np.ndarray] = []
    for variant in AREA_VARIANTS:
        label = output_root / variant / "labels" / f"{first_stem}.txt"
        panel = image.copy()
        overlay = image.copy()
        for line in label.read_text(encoding="utf-8").splitlines():
            values = [float(v) for v in line.split()[1:]]
            points = np.array(
                [[int(values[i] * (w - 1)), int(values[i + 1] * (h - 1))] for i in range(0, len(values), 2)],
                dtype=np.int32,
            )
            cv2.fillPoly(overlay, [points], colors[variant])
            cv2.polylines(panel, [points], True, colors[variant], 2)
        panel = cv2.addWeighted(overlay, 0.30, panel, 0.70, 0)
        cv2.putText(panel, variant, (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colors[variant], 2, cv2.LINE_AA)
        panels.append(panel)
    cv2.imwrite(str(output_root / "reports" / f"preview_area_controlled_{first_stem}.jpg"), np.vstack(panels))


def generate_area_controlled_variants(
    master_dataset: Path,
    output_root: Path,
    config: AreaControlConfig,
    overwrite: bool = False,
) -> AreaControlledSummary:
    master_dataset = Path(master_dataset)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "reports").mkdir(parents=True, exist_ok=True)
    for variant in AREA_VARIANTS:
        _write_dataset_files(output_root, variant)

    rows: list[dict[str, str | int | float]] = []
    first_stem: str | None = None
    image_paths = sorted((master_dataset / "images").glob("*.png"))
    for image_path in image_paths:
        stem = image_path.stem
        master_mask = _read_master_mask(master_dataset / "labels" / f"{stem}.txt", image_path)
        candidates = build_area_controlled_candidates(master_mask, config)
        selected = select_area_controlled_variants(candidates, config, mask=master_mask)
        if first_stem is None:
            first_stem = stem

        for variant, item in selected.items():
            image_out = output_root / variant / "images" / f"{stem}.png"
            label_out = output_root / variant / "labels" / f"{stem}.txt"
            if overwrite or not image_out.exists():
                shutil.copy2(image_path, image_out)
            if overwrite or not label_out.exists():
                label_out.write_text("\n".join(item["segments"]) + "\n", encoding="utf-8")
            rows.append(
                {
                    "image_id": stem,
                    "variant": variant,
                    "epsilon_ratio": item["epsilon_ratio"],
                    "points": item["points"],
                    "mask_iou": item["mask_iou"],
                    "boundary_iou": item["boundary_iou"],
                    "hd95": item["hd95"],
                    "in_target_range": config.target_min_iou <= float(item["mask_iou"]) <= config.target_max_iou,
                    "candidate_count_in_range": len(candidates),
                }
            )

    stats_path = output_root / "reports" / "area_controlled_stats.csv"
    with stats_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "variant",
                "epsilon_ratio",
                "points",
                "mask_iou",
                "boundary_iou",
                "hd95",
                "in_target_range",
                "candidate_count_in_range",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary_lines = [
        "# KITTI Area-Controlled Label Variants",
        "",
        "Selection rule: keep Mask IoU controlled, then assign low/mid/high by boundary quality "
        "(Boundary IoU high, HD95 low).",
        "",
        "| variant | samples | avg points | Mask IoU | Boundary IoU | HD95 | in target range |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for variant in AREA_VARIANTS:
        subset = [row for row in rows if row["variant"] == variant]
        samples = len(subset)
        avg_points = sum(float(row["points"]) for row in subset) / samples
        avg_mask = sum(float(row["mask_iou"]) for row in subset) / samples
        avg_boundary = sum(float(row["boundary_iou"]) for row in subset) / samples
        avg_hd95 = sum(float(row["hd95"]) for row in subset) / samples
        in_range = sum(1 for row in subset if row["in_target_range"])
        summary_lines.append(
            f"| {variant} | {samples} | {avg_points:.2f} | {avg_mask:.4f} | "
            f"{avg_boundary:.4f} | {avg_hd95:.2f} | {in_range}/{samples} |"
        )
    (output_root / "reports" / "area_controlled_summary.md").write_text(
        "\n".join(summary_lines) + "\n",
        encoding="utf-8",
    )

    if first_stem is not None:
        _write_preview(master_dataset, output_root, first_stem)

    return AreaControlledSummary(samples=len(image_paths), output_root=output_root)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate area-controlled low/mid/high KITTI label variants.")
    parser.add_argument(
        "--master-dataset",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo/area_controlled_variants"),
    )
    parser.add_argument("--target-min-iou", type=float, default=0.96)
    parser.add_argument("--target-max-iou", type=float, default=0.99)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = generate_area_controlled_variants(
        master_dataset=args.master_dataset,
        output_root=args.output_root,
        config=AreaControlConfig(target_min_iou=args.target_min_iou, target_max_iou=args.target_max_iou),
        overwrite=args.overwrite,
    )
    print(f"Generated area-controlled variants for {summary.samples} samples: {summary.output_root}")


if __name__ == "__main__":
    main()
