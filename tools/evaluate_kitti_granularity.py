from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from ultralytics import YOLO


VARIANT_RUNS = {
    "low_anchor": Path("runs/segment/kitti_low_anchor_seed20260515/weights/best.pt"),
    "mid_anchor": Path("runs/segment/kitti_mid_anchor_seed20260515/weights/best.pt"),
    "high_anchor": Path("runs/segment/kitti_high_anchor_seed20260515/weights/best.pt"),
}


@dataclass(frozen=True)
class EvalSummary:
    variant: str
    samples: int
    mask_iou: float
    boundary_iou: float
    hd95: float
    empty_pred_rate: float


def parse_variant_runs(value: str) -> dict[str, Path]:
    runs: dict[str, Path] = {}
    if not value.strip():
        raise ValueError("variant run mapping cannot be empty")
    for item in value.split(","):
        if "=" not in item:
            raise ValueError(f"invalid variant run mapping: {item}")
        variant, path = item.split("=", 1)
        variant = variant.strip()
        path = path.strip()
        if not variant or not path:
            raise ValueError(f"invalid variant run mapping: {item}")
        runs[variant] = Path(path)
    return runs


def yolo_segments_to_mask(lines: list[str], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 7:
            continue
        coords = [float(value) for value in parts[1:]]
        if len(coords) % 2 != 0:
            continue
        points = np.array(
            [
                [
                    int(round(min(max(coords[i], 0.0), 1.0) * (width - 1))),
                    int(round(min(max(coords[i + 1], 0.0), 1.0) * (height - 1))),
                ]
                for i in range(0, len(coords), 2)
            ],
            dtype=np.int32,
        )
        if len(points) >= 3:
            cv2.fillPoly(mask, [points], 1)
    return mask


def mask_iou(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_bool = pred.astype(bool)
    gt_bool = gt.astype(bool)
    union = np.logical_or(pred_bool, gt_bool).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred_bool, gt_bool).sum() / union)


def _mask_boundary(mask: np.ndarray) -> np.ndarray:
    mask_bool = mask.astype(bool)
    if not mask_bool.any():
        return np.zeros_like(mask_bool)
    eroded = binary_erosion(mask_bool, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return np.logical_xor(mask_bool, eroded)


def _dilate_boundary(boundary: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return boundary.astype(bool)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(boundary.astype(np.uint8), kernel).astype(bool)


def boundary_iou(pred: np.ndarray, gt: np.ndarray, dilation_ratio: float = 0.02) -> float:
    diag = math.sqrt(pred.shape[0] ** 2 + pred.shape[1] ** 2)
    radius = max(1, int(round(diag * dilation_ratio)))
    pred_region = np.logical_and(pred.astype(bool), _dilate_boundary(_mask_boundary(pred), radius))
    gt_region = np.logical_and(gt.astype(bool), _dilate_boundary(_mask_boundary(gt), radius))
    union = np.logical_or(pred_region, gt_region).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred_region, gt_region).sum() / union)


def hd95(pred: np.ndarray, gt: np.ndarray) -> float:
    pred_boundary = _mask_boundary(pred)
    gt_boundary = _mask_boundary(gt)
    if not pred_boundary.any() and not gt_boundary.any():
        return 0.0
    if not pred_boundary.any() or not gt_boundary.any():
        return float("inf")

    dist_to_gt = distance_transform_edt(~gt_boundary)
    dist_to_pred = distance_transform_edt(~pred_boundary)
    distances = np.concatenate([dist_to_gt[pred_boundary], dist_to_pred[gt_boundary]])
    if distances.size == 0:
        return 0.0
    return float(np.percentile(distances, 95))


def _load_gt_mask(label_path: Path, image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"failed to read image: {image_path}")
    height, width = image.shape[:2]
    lines = label_path.read_text(encoding="utf-8").splitlines()
    return yolo_segments_to_mask(lines, height=height, width=width)


def _prediction_to_mask(result, height: int, width: int) -> np.ndarray:
    pred = np.zeros((height, width), dtype=np.uint8)
    masks = getattr(result, "masks", None)
    if masks is None or masks.data is None:
        return pred

    mask_data = masks.data.detach().cpu().numpy()
    for item in mask_data:
        resized = cv2.resize(item.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
        pred = np.logical_or(pred, resized >= 0.5)
    return pred.astype(np.uint8)


def evaluate_variant(
    variant: str,
    weights: Path,
    dataset_root: Path,
    output_dir: Path,
    imgsz: int = 640,
    conf: float = 0.25,
    device: str = "0",
) -> EvalSummary:
    test_images = sorted((dataset_root / variant / "images" / "test").glob("*.png"))
    if not test_images:
        raise FileNotFoundError(f"no test images found for {variant}: {dataset_root / variant / 'images' / 'test'}")
    if not weights.exists():
        raise FileNotFoundError(weights)

    model = YOLO(str(weights))
    rows: list[dict[str, str | float | int]] = []
    empty_pred = 0

    for image_path in test_images:
        label_path = dataset_root / variant / "labels" / "test" / f"{image_path.stem}.txt"
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"failed to read image: {image_path}")
        height, width = image.shape[:2]
        gt_mask = _load_gt_mask(label_path, image_path)
        results = model.predict(str(image_path), imgsz=imgsz, conf=conf, device=device, verbose=False)
        pred_mask = _prediction_to_mask(results[0], height=height, width=width)
        if not pred_mask.any():
            empty_pred += 1

        rows.append(
            {
                "variant": variant,
                "image_id": image_path.stem,
                "mask_iou": mask_iou(pred_mask, gt_mask),
                "boundary_iou": boundary_iou(pred_mask, gt_mask),
                "hd95": hd95(pred_mask, gt_mask),
                "pred_pixels": int(pred_mask.sum()),
                "gt_pixels": int(gt_mask.sum()),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    detail_path = output_dir / f"{variant}_test_metrics.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["variant", "image_id", "mask_iou", "boundary_iou", "hd95", "pred_pixels", "gt_pixels"],
        )
        writer.writeheader()
        writer.writerows(rows)

    def avg(key: str) -> float:
        values = [float(row[key]) for row in rows]
        finite = [value for value in values if math.isfinite(value)]
        return float(sum(finite) / len(finite)) if finite else float("inf")

    return EvalSummary(
        variant=variant,
        samples=len(rows),
        mask_iou=avg("mask_iou"),
        boundary_iou=avg("boundary_iou"),
        hd95=avg("hd95"),
        empty_pred_rate=empty_pred / len(rows),
    )


def write_summary(summaries: list[EvalSummary], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["variant", "samples", "mask_iou", "boundary_iou", "hd95", "empty_pred_rate"],
        )
        writer.writeheader()
        for item in summaries:
            writer.writerow(
                {
                    "variant": item.variant,
                    "samples": item.samples,
                    "mask_iou": item.mask_iou,
                    "boundary_iou": item.boundary_iou,
                    "hd95": item.hd95,
                    "empty_pred_rate": item.empty_pred_rate,
                }
            )

    md_path = output_dir / "summary.md"
    lines = [
        "# KITTI Granularity Test Metrics",
        "",
        "| variant | samples | Mask IoU | Boundary IoU | HD95 | empty pred rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in summaries:
        lines.append(
            f"| {item.variant} | {item.samples} | {item.mask_iou:.4f} | "
            f"{item.boundary_iou:.4f} | {item.hd95:.2f} | {item.empty_pred_rate:.4f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate KITTI granularity models on the fixed test split.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo/experiment_trainsets"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/推论实验设计/results/kitti_granularity_seed20260515"),
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument(
        "--variant-runs",
        type=str,
        default=None,
        help="Comma-separated variant=weights mapping. Defaults to the original low/mid/high experiment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = []
    variant_runs = parse_variant_runs(args.variant_runs) if args.variant_runs else VARIANT_RUNS
    for variant, weights in variant_runs.items():
        print(f"Evaluating {variant}: {weights}")
        summaries.append(
            evaluate_variant(
                variant=variant,
                weights=weights,
                dataset_root=args.dataset_root,
                output_dir=args.output_dir,
                imgsz=args.imgsz,
                conf=args.conf,
                device=args.device,
            )
        )
    write_summary(summaries, args.output_dir)
    print(f"Evaluation complete. Results: {args.output_dir}")


if __name__ == "__main__":
    main()
