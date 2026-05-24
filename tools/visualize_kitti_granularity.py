from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

try:
    from tools.evaluate_kitti_granularity import (
        VARIANT_RUNS,
        parse_variant_runs,
        _load_gt_mask,
        _prediction_to_mask,
    )
except ModuleNotFoundError:
    from evaluate_kitti_granularity import (
        VARIANT_RUNS,
        parse_variant_runs,
        _load_gt_mask,
        _prediction_to_mask,
    )


COLORS = {
    "master": (255, 255, 255),
    "low_anchor": (0, 0, 255),
    "mid_anchor": (0, 255, 255),
    "high_anchor": (0, 255, 0),
    "area_low_anchor": (0, 0, 255),
    "area_mid_anchor": (0, 255, 255),
    "area_high_anchor": (0, 255, 0),
}


def select_visual_check_cases(metrics: pd.DataFrame, per_group: int = 5) -> dict[str, list[str]]:
    data = metrics.copy()
    data["hd95_gain"] = data["low_hd95"] - data["high_hd95"]
    data["boundary_gain"] = data["high_boundary_iou"] - data["low_boundary_iou"]
    data["neutral_score"] = data["hd95_gain"].abs() + data["boundary_gain"].abs() * 100.0

    return {
        "best_high": data.sort_values(["hd95_gain", "boundary_gain"], ascending=[False, False])
        .head(per_group)["image_id"]
        .tolist(),
        "worst_high": data.sort_values(["hd95_gain", "boundary_gain"], ascending=[True, True])
        .head(per_group)["image_id"]
        .tolist(),
        "neutral": data.sort_values("neutral_score", ascending=True).head(per_group)["image_id"].tolist(),
    }


def select_pair_visual_check_cases(
    metrics: pd.DataFrame,
    left_variant: str,
    right_variant: str,
    per_group: int = 5,
) -> dict[str, list[str]]:
    data = metrics.copy()
    left_boundary = f"{left_variant}_boundary_iou"
    right_boundary = f"{right_variant}_boundary_iou"
    left_hd95 = f"{left_variant}_hd95"
    right_hd95 = f"{right_variant}_hd95"
    for column in [left_boundary, right_boundary, left_hd95, right_hd95]:
        if column not in data.columns:
            raise KeyError(f"missing metric column: {column}")

    data["left_boundary_gain"] = data[left_boundary] - data[right_boundary]
    data["right_hd95_gain"] = data[left_hd95] - data[right_hd95]
    data["neutral_score"] = data["left_boundary_gain"].abs() * 100.0 + data["right_hd95_gain"].abs()

    return {
        f"{left_variant}_boundary_better": data.sort_values(
            ["left_boundary_gain", "right_hd95_gain"],
            ascending=[False, True],
        )
        .head(per_group)["image_id"]
        .tolist(),
        f"{right_variant}_hd95_better": data.sort_values(
            ["right_hd95_gain", "left_boundary_gain"],
            ascending=[False, True],
        )
        .head(per_group)["image_id"]
        .tolist(),
        "neutral": data.sort_values("neutral_score", ascending=True).head(per_group)["image_id"].tolist(),
    }


def overlay_boundaries(image: np.ndarray, masks: dict[str, np.ndarray]) -> np.ndarray:
    out = image.copy()
    for name, mask in masks.items():
        color = COLORS.get(name, (255, 0, 255))
        contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, contours, -1, color, 3)
    return out


def _metric_prefix(variant: str) -> str:
    if variant in {"low_anchor", "mid_anchor", "high_anchor"}:
        return variant.split("_")[0]
    return variant


def _load_metrics(results_dir: Path, variants: list[str] | None = None) -> pd.DataFrame:
    if variants is None:
        variants = ["low_anchor", "mid_anchor", "high_anchor"]
    frames: list[pd.DataFrame] = []
    for variant in variants:
        path = results_dir / f"{variant}_test_metrics.csv"
        df = pd.read_csv(path)
        prefix = _metric_prefix(variant)
        df = df[["image_id", "mask_iou", "boundary_iou", "hd95"]].rename(
            columns={
                "mask_iou": f"{prefix}_mask_iou",
                "boundary_iou": f"{prefix}_boundary_iou",
                "hd95": f"{prefix}_hd95",
            }
        )
        frames.append(df)

    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on="image_id", how="inner")
    return merged


def _predict_masks(image_path: Path, models: dict[str, YOLO], imgsz: int, conf: float, device: str) -> dict[str, np.ndarray]:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"failed to read image: {image_path}")
    height, width = image.shape[:2]
    masks: dict[str, np.ndarray] = {}
    for variant, model in models.items():
        result = model.predict(str(image_path), imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
        masks[variant] = _prediction_to_mask(result, height=height, width=width)
    return masks


def _label_for_variant(variant: str) -> str:
    return variant.replace("_anchor", "").replace("area_", "area ")


def _write_legend(image: np.ndarray, variants: list[str]) -> np.ndarray:
    out = image.copy()
    items = [("master", "master")] + [(variant, _label_for_variant(variant)) for variant in variants]
    x = 18
    y = 30
    for name, label in items:
        color = COLORS.get(name, (255, 0, 255))
        cv2.line(out, (x, y), (x + 38, y), color, 4)
        cv2.putText(out, label, (x + 48, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
        x += max(150, len(label) * 18 + 90)
    return out


def generate_visual_checks(
    dataset_root: Path,
    results_dir: Path,
    output_dir: Path,
    variants: list[str] | None = None,
    variant_runs: dict[str, Path] | None = None,
    compare_left: str = "low_anchor",
    compare_right: str = "high_anchor",
    per_group: int = 5,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str = "0",
) -> dict[str, list[str]]:
    dataset_root = Path(dataset_root)
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if variants is None:
        variants = ["low_anchor", "mid_anchor", "high_anchor"]
    if variant_runs is None:
        variant_runs = {variant: VARIANT_RUNS[variant] for variant in variants}

    metrics = _load_metrics(results_dir, variants=variants)
    if variants == ["low_anchor", "mid_anchor", "high_anchor"] and compare_left == "low_anchor" and compare_right == "high_anchor":
        cases = select_visual_check_cases(metrics, per_group=per_group)
    else:
        cases = select_pair_visual_check_cases(metrics, compare_left, compare_right, per_group=per_group)
    models = {variant: YOLO(str(variant_runs[variant])) for variant in variants}

    rows: list[dict[str, str]] = []
    for group, image_ids in cases.items():
        group_dir = output_dir / group
        group_dir.mkdir(parents=True, exist_ok=True)
        for image_id in image_ids:
            reference_variant = variants[0]
            image_path = dataset_root / reference_variant / "images" / "test" / f"{image_id}.png"
            label_path = dataset_root / reference_variant / "labels" / "test" / f"{image_id}.txt"
            image = cv2.imread(str(image_path))
            if image is None:
                raise ValueError(f"failed to read image: {image_path}")
            master = _load_gt_mask(label_path, image_path)
            pred_masks = _predict_masks(image_path, models=models, imgsz=imgsz, conf=conf, device=device)
            vis = overlay_boundaries(image, {"master": master, **pred_masks})
            vis = _write_legend(vis, variants=variants)
            out_path = group_dir / f"{image_id}.jpg"
            cv2.imwrite(str(out_path), vis)

            metric_row = metrics[metrics["image_id"] == image_id].iloc[0].to_dict()
            left_prefix = _metric_prefix(compare_left)
            right_prefix = _metric_prefix(compare_right)
            rows.append(
                {
                    "group": group,
                    "image_id": image_id,
                    "output": str(out_path),
                    f"{compare_left}_hd95": f"{metric_row[f'{left_prefix}_hd95']:.4f}",
                    f"{compare_right}_hd95": f"{metric_row[f'{right_prefix}_hd95']:.4f}",
                    f"{compare_left}_boundary_iou": f"{metric_row[f'{left_prefix}_boundary_iou']:.4f}",
                    f"{compare_right}_boundary_iou": f"{metric_row[f'{right_prefix}_boundary_iou']:.4f}",
                }
            )

    manifest = output_dir / "visual_check_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "group",
                "image_id",
                "output",
                f"{compare_left}_hd95",
                f"{compare_right}_hd95",
                f"{compare_left}_boundary_iou",
                f"{compare_right}_boundary_iou",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    readme = output_dir / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# KITTI Granularity Visual Checks",
                "",
                "Legend: white=master, red=low/area_low, yellow=mid/area_mid, green=high/area_high.",
                "",
                f"- Comparison left: `{compare_left}`.",
                f"- Comparison right: `{compare_right}`.",
                f"- Variants: `{', '.join(variants)}`.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate visual boundary checks for KITTI granularity experiment.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo/experiment_trainsets"),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("docs/推论实验设计/results/kitti_granularity_seed20260515"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/推论实验设计/results/kitti_granularity_seed20260515/visual_checks"),
    )
    parser.add_argument("--per-group", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument(
        "--variants",
        type=str,
        default="low_anchor,mid_anchor,high_anchor",
        help="Comma-separated variant names to visualize.",
    )
    parser.add_argument(
        "--variant-runs",
        type=str,
        default=None,
        help="Comma-separated variant=weights mapping. Defaults to original low/mid/high weights.",
    )
    parser.add_argument("--compare-left", type=str, default="low_anchor")
    parser.add_argument("--compare-right", type=str, default="high_anchor")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variants = [part.strip() for part in args.variants.split(",") if part.strip()]
    variant_runs = parse_variant_runs(args.variant_runs) if args.variant_runs else None
    cases = generate_visual_checks(
        dataset_root=args.dataset_root,
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        variants=variants,
        variant_runs=variant_runs,
        compare_left=args.compare_left,
        compare_right=args.compare_right,
        per_group=args.per_group,
        imgsz=args.imgsz,
        conf=args.conf,
        device=args.device,
    )
    print(f"Visual checks written to {args.output_dir}")
    for group, image_ids in cases.items():
        print(f"{group}: {', '.join(image_ids)}")


if __name__ == "__main__":
    main()
