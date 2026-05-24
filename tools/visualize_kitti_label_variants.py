from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

try:
    from tools.evaluate_kitti_granularity import yolo_segments_to_mask
except ModuleNotFoundError:
    from evaluate_kitti_granularity import yolo_segments_to_mask


COLORS = {
    "master": (255, 255, 255),
    "area_low_anchor": (0, 0, 255),
    "area_mid_anchor": (0, 255, 255),
    "area_high_anchor": (0, 255, 0),
}


def collect_image_ids_from_manifest(manifest_path: Path) -> list[str]:
    seen: set[str] = set()
    image_ids: list[str] = []
    with Path(manifest_path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_id = (row.get("image_id") or "").strip()
            if image_id and image_id not in seen:
                seen.add(image_id)
                image_ids.append(image_id)
    return image_ids


def label_to_mask(label_path: Path, height: int, width: int) -> np.ndarray:
    lines = Path(label_path).read_text(encoding="utf-8").splitlines()
    return yolo_segments_to_mask(lines, height=height, width=width)


def overlay_label_boundaries(image: np.ndarray, masks: dict[str, np.ndarray]) -> np.ndarray:
    out = image.copy()
    for name, mask in masks.items():
        color = COLORS.get(name, (255, 0, 255))
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        width = 4 if name == "master" else 3
        cv2.drawContours(out, contours, -1, color, width)
    return out


def add_legend(image: np.ndarray, variants: list[str]) -> np.ndarray:
    out = image.copy()
    items = [("master", "master")] + [(variant, variant.replace("area_", "").replace("_anchor", "")) for variant in variants]
    x = 18
    y = 30
    for name, label in items:
        color = COLORS.get(name, (255, 0, 255))
        cv2.line(out, (x, y), (x + 38, y), color, 4)
        cv2.putText(out, label, (x + 48, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        x += max(145, len(label) * 18 + 85)
    return out


def generate_label_variant_visuals(
    master_dataset: Path,
    variants_root: Path,
    output_dir: Path,
    image_ids: list[str],
    variants: list[str],
) -> list[dict[str, str]]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str]] = []

    for image_id in image_ids:
        image_path = Path(master_dataset) / "images" / f"{image_id}.png"
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"failed to read image: {image_path}")
        height, width = image.shape[:2]

        masks = {
            "master": label_to_mask(Path(master_dataset) / "labels" / f"{image_id}.txt", height, width)
        }
        for variant in variants:
            masks[variant] = label_to_mask(Path(variants_root) / variant / "labels" / f"{image_id}.txt", height, width)

        visual = overlay_label_boundaries(image, masks)
        visual = add_legend(visual, variants)
        output_path = output_dir / f"{image_id}.jpg"
        cv2.imwrite(str(output_path), visual)
        rows.append({"image_id": image_id, "output": str(output_path)})

    manifest = output_dir / "label_variant_visual_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "output"])
        writer.writeheader()
        writer.writerows(rows)

    readme = output_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# KITTI Area-Controlled Label Variant Visual Checks",
                "",
                "This directory visualizes generated labels, not model predictions.",
                "",
                "Legend:",
                "",
                "- white: master label",
                "- red: area_low_anchor label",
                "- yellow: area_mid_anchor label",
                "- green: area_high_anchor label",
                "",
                "Use these images to inspect whether the area-controlled degradation strategy is too aggressive or creates unnatural boundaries.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize KITTI master and area-controlled label variants.")
    parser.add_argument(
        "--master-dataset",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo"),
    )
    parser.add_argument(
        "--variants-root",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo/area_controlled_variants"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("docs/推论实验设计/results/kitti_area_controlled_seed20260515/visual_checks/visual_check_manifest.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/推论实验设计/results/kitti_area_controlled_seed20260515/label_variant_visual_checks"),
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="area_low_anchor,area_mid_anchor,area_high_anchor",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variants = [part.strip() for part in args.variants.split(",") if part.strip()]
    image_ids = collect_image_ids_from_manifest(args.manifest)
    rows = generate_label_variant_visuals(
        master_dataset=args.master_dataset,
        variants_root=args.variants_root,
        output_dir=args.output_dir,
        image_ids=image_ids,
        variants=variants,
    )
    print(f"Wrote {len(rows)} label-variant visual checks to {args.output_dir}")


if __name__ == "__main__":
    main()
