from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

try:
    from tools.evaluate_kitti_granularity import yolo_segments_to_mask
except ModuleNotFoundError:
    from evaluate_kitti_granularity import yolo_segments_to_mask


FIELDNAMES = [
    "image_id",
    "scenario",
    "difficulty",
    "boundary_critical",
    "occlusion",
    "complex_boundary",
    "notes",
]


def _read_existing_rows(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            image_id = row.get("image_id", "").strip()
            if image_id:
                rows[image_id] = {field: row.get(field, "") for field in FIELDNAMES}
        return rows


def _default_row(image_id: str) -> dict[str, str]:
    return {
        "image_id": image_id,
        "scenario": "",
        "difficulty": "",
        "boundary_critical": "",
        "occlusion": "",
        "complex_boundary": "",
        "notes": "",
    }


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def _load_label_mask(label_path: Path, height: int, width: int) -> np.ndarray:
    if not label_path.exists():
        return np.zeros((height, width), dtype=np.uint8)
    lines = label_path.read_text(encoding="utf-8").splitlines()
    return yolo_segments_to_mask(lines, height=height, width=width)


def _draw_label_boundary(image: np.ndarray, label_path: Path) -> np.ndarray:
    out = image.copy()
    height, width = out.shape[:2]
    mask = _load_label_mask(label_path, height=height, width=width)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (255, 255, 255), 3)
    return out


def _make_panel(image_path: Path, label_path: Path, thumb_width: int) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"failed to read image: {image_path}")
    image = _draw_label_boundary(image, label_path)
    height, width = image.shape[:2]
    thumb_height = max(1, int(round(height * thumb_width / width)))
    thumb = cv2.resize(image, (thumb_width, thumb_height), interpolation=cv2.INTER_AREA)
    header = np.full((36, thumb_width, 3), 245, dtype=np.uint8)
    cv2.putText(header, image_path.stem, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
    return np.vstack([header, thumb])


def _pad_panel(panel: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
    out = np.full((target_height, target_width, 3), 255, dtype=np.uint8)
    height, width = panel.shape[:2]
    out[:height, :width] = panel
    return out


def write_contact_sheets(
    image_paths: list[Path],
    label_dir: Path,
    output_dir: Path,
    columns: int = 3,
    rows_per_sheet: int = 4,
    thumb_width: int = 420,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if columns <= 0 or rows_per_sheet <= 0:
        raise ValueError("columns and rows_per_sheet must be positive")

    per_sheet = columns * rows_per_sheet
    sheet_paths: list[Path] = []
    for page_idx in range(math.ceil(len(image_paths) / per_sheet)):
        chunk = image_paths[page_idx * per_sheet : (page_idx + 1) * per_sheet]
        panels = [_make_panel(path, label_dir / f"{path.stem}.txt", thumb_width=thumb_width) for path in chunk]
        max_height = max(panel.shape[0] for panel in panels)
        padded = [_pad_panel(panel, max_height, thumb_width) for panel in panels]
        blank = np.full((max_height, thumb_width, 3), 255, dtype=np.uint8)

        grid_rows: list[np.ndarray] = []
        for row_idx in range(rows_per_sheet):
            row_panels = padded[row_idx * columns : (row_idx + 1) * columns]
            while len(row_panels) < columns:
                row_panels.append(blank.copy())
            grid_rows.append(np.hstack(row_panels))
        sheet = np.vstack(grid_rows)
        out_path = output_dir / f"kitti_test_scenario_sheet_{page_idx + 1:03d}.jpg"
        cv2.imwrite(str(out_path), sheet)
        sheet_paths.append(out_path)
    return sheet_paths


def build_scenario_manifest(
    dataset_root: Path,
    variant: str,
    output_csv: Path,
    contact_sheet_dir: Path,
    overwrite: bool = False,
    columns: int = 3,
    rows_per_sheet: int = 4,
    thumb_width: int = 420,
) -> list[dict[str, str]]:
    dataset_root = Path(dataset_root)
    image_dir = dataset_root / variant / "images" / "test"
    label_dir = dataset_root / variant / "labels" / "test"
    image_paths = sorted(image_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"no test images found: {image_dir}")

    existing = _read_existing_rows(output_csv) if not overwrite else {}
    rows = [existing.get(path.stem, _default_row(path.stem)) for path in image_paths]
    _write_manifest(output_csv, rows)
    write_contact_sheets(
        image_paths=image_paths,
        label_dir=label_dir,
        output_dir=contact_sheet_dir,
        columns=columns,
        rows_per_sheet=rows_per_sheet,
        thumb_width=thumb_width,
    )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build KITTI test scenario manifest and contact sheets.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/public_master_masks/kitti_road_roi_yolo/experiment_trainsets"),
    )
    parser.add_argument("--variant", type=str, default="low_anchor")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("docs/推论实验设计/results/kitti_granularity_multiseed/test_scenario_manifest.csv"),
    )
    parser.add_argument(
        "--contact-sheet-dir",
        type=Path,
        default=Path("docs/推论实验设计/results/kitti_granularity_multiseed/test_scenario_contact_sheets"),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--columns", type=int, default=3)
    parser.add_argument("--rows-per-sheet", type=int, default=4)
    parser.add_argument("--thumb-width", type=int, default=420)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_scenario_manifest(
        dataset_root=args.dataset_root,
        variant=args.variant,
        output_csv=args.output_csv,
        contact_sheet_dir=args.contact_sheet_dir,
        overwrite=args.overwrite,
        columns=args.columns,
        rows_per_sheet=args.rows_per_sheet,
        thumb_width=args.thumb_width,
    )
    print(f"Wrote {len(rows)} scenario rows to {args.output_csv}")
    print(f"Contact sheets: {args.contact_sheet_dir}")


if __name__ == "__main__":
    main()
