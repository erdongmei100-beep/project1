from __future__ import annotations

import argparse
import csv
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


KITTI_ROAD_RGB = np.array([255, 0, 255], dtype=np.uint8)
IMAGE_RE = re.compile(r"^(um|umm|uu)_(\d{6})\.png$")
ROAD_GT_RE = re.compile(r"^(um|umm|uu)_road_(\d{6})\.png$")


@dataclass(frozen=True)
class ConversionSummary:
    converted: int
    skipped: int
    empty_masks: int
    output_dir: Path


def parse_kitti_image_key(filename: str) -> tuple[str, str] | None:
    match = IMAGE_RE.match(Path(filename).name)
    if not match:
        return None
    return match.group(1), match.group(2)


def parse_kitti_road_gt_key(filename: str) -> tuple[str, str] | None:
    match = ROAD_GT_RE.match(Path(filename).name)
    if not match:
        return None
    return match.group(1), match.group(2)


def extract_kitti_road_mask(gt_rgb: np.ndarray) -> np.ndarray:
    """Return a binary road mask from KITTI road ground truth RGB colors."""
    if gt_rgb.ndim != 3 or gt_rgb.shape[2] != 3:
        raise ValueError("KITTI ground truth image must be an RGB image")
    return np.all(gt_rgb == KITTI_ROAD_RGB, axis=2).astype(np.uint8)


def mask_to_yolo_segments(
    mask: np.ndarray,
    class_id: int = 0,
    min_area: float = 100.0,
    epsilon_ratio: float = 0.002,
) -> list[str]:
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D binary array")

    height, width = mask.shape
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    segments: list[str] = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue

        epsilon = max(1.0, epsilon_ratio * cv2.arcLength(contour, closed=True))
        approx = cv2.approxPolyDP(contour, epsilon, closed=True).reshape(-1, 2)
        if len(approx) < 3:
            continue

        values: list[str] = [str(class_id)]
        for x, y in approx:
            nx = min(max(float(x) / max(width - 1, 1), 0.0), 1.0)
            ny = min(max(float(y) / max(height - 1, 1), 0.0), 1.0)
            values.append(f"{nx:.6f}")
            values.append(f"{ny:.6f}")
        segments.append(" ".join(values))

    return segments


def _read_png_from_zip(zf: zipfile.ZipFile, name: str) -> np.ndarray:
    data = np.frombuffer(zf.read(name), dtype=np.uint8)
    image_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"failed to decode image from zip: {name}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def _build_name_map(names: Iterable[str], parser) -> dict[tuple[str, str], str]:
    mapping: dict[tuple[str, str], str] = {}
    for name in names:
        key = parser(Path(name).name)
        if key is not None:
            mapping[key] = name
    return mapping


def convert_kitti_road_zip(
    zip_path: Path,
    output_dir: Path,
    class_id: int = 0,
    max_items: int | None = None,
    overwrite: bool = False,
    min_area: float = 100.0,
    epsilon_ratio: float = 0.002,
) -> ConversionSummary:
    zip_path = Path(zip_path)
    output_dir = Path(output_dir)
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)

    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    reports_dir = output_dir / "reports"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0
    empty_masks = 0
    manifest_rows: list[dict[str, str | int]] = []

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
            image_name = image_map[(prefix, index)]
            gt_name = gt_map[(prefix, index)]
            output_stem = f"{prefix}_{index}"
            image_output = images_dir / f"{output_stem}.png"
            label_output = labels_dir / f"{output_stem}.txt"

            if image_output.exists() and label_output.exists() and not overwrite:
                skipped += 1
                continue

            gt_rgb = _read_png_from_zip(zf, gt_name)
            mask = extract_kitti_road_mask(gt_rgb)
            segments = mask_to_yolo_segments(mask, class_id=class_id, min_area=min_area, epsilon_ratio=epsilon_ratio)
            if not segments:
                empty_masks += 1

            with zf.open(image_name) as src, image_output.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            label_output.write_text("\n".join(segments) + ("\n" if segments else ""), encoding="utf-8")

            converted += 1
            manifest_rows.append(
                {
                    "image": str(image_output.relative_to(output_dir)).replace("\\", "/"),
                    "label": str(label_output.relative_to(output_dir)).replace("\\", "/"),
                    "source_image": image_name,
                    "source_gt": gt_name,
                    "prefix": prefix,
                    "index": index,
                    "segments": len(segments),
                    "road_pixels": int(mask.sum()),
                }
            )

    manifest_path = reports_dir / "conversion_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image", "label", "source_image", "source_gt", "prefix", "index", "segments", "road_pixels"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    report_path = reports_dir / "conversion_report.txt"
    report_path.write_text(
        "\n".join(
            [
                "KITTI Road to YOLO segmentation conversion",
                f"zip_path: {zip_path}",
                f"output_dir: {output_dir}",
                f"converted: {converted}",
                f"skipped: {skipped}",
                f"empty_masks: {empty_masks}",
                f"manifest: {manifest_path}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return ConversionSummary(converted=converted, skipped=skipped, empty_masks=empty_masks, output_dir=output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert KITTI Road ground truth masks to YOLO segmentation labels.")
    parser.add_argument(
        "--zip",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo/raw/data_road.zip"),
        help="Path to KITTI data_road.zip.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo"),
        help="Output dataset directory containing images/ and labels/.",
    )
    parser.add_argument("--max-items", type=int, default=None, help="Optional maximum number of training samples.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing converted images and labels.")
    parser.add_argument("--min-area", type=float, default=100.0, help="Minimum contour area in pixels.")
    parser.add_argument(
        "--epsilon-ratio",
        type=float,
        default=0.002,
        help="Polygon simplification ratio relative to contour perimeter.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = convert_kitti_road_zip(
        zip_path=args.zip,
        output_dir=args.output,
        max_items=args.max_items,
        overwrite=args.overwrite,
        min_area=args.min_area,
        epsilon_ratio=args.epsilon_ratio,
    )
    print(
        f"Converted {summary.converted} KITTI road samples "
        f"(skipped={summary.skipped}, empty_masks={summary.empty_masks}) into {summary.output_dir}"
    )


if __name__ == "__main__":
    main()
