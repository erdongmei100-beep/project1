from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def _iter_videos(directory: Path) -> Iterable[Path]:
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
            yield path


def _apply_jpeg_compression(frame: np.ndarray, quality: int) -> np.ndarray:
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return frame
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return decoded if decoded is not None else frame


def _adjust_low_light(frame: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    return cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)


def _down_up_sample(frame: np.ndarray, scale: float) -> np.ndarray:
    h, w = frame.shape[:2]
    down_w = max(2, int(round(w * scale)))
    down_h = max(2, int(round(h * scale)))
    down = cv2.resize(frame, (down_w, down_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)


def degrade_light(frame: np.ndarray) -> np.ndarray:
    degraded = cv2.GaussianBlur(frame, (3, 3), 0.8)
    degraded = _adjust_low_light(degraded, alpha=0.90, beta=-8)
    degraded = _apply_jpeg_compression(degraded, quality=55)
    return degraded


def degrade_heavy(frame: np.ndarray) -> np.ndarray:
    degraded = _down_up_sample(frame, scale=0.72)
    degraded = cv2.GaussianBlur(degraded, (7, 7), 1.6)
    degraded = _adjust_low_light(degraded, alpha=0.72, beta=-22)
    degraded = _apply_jpeg_compression(degraded, quality=28)
    return degraded


def process_video(input_path: Path, output_path: Path, transform: Callable[[np.ndarray], np.ndarray]) -> None:
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {input_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Failed to create output video: {output_path}")

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            writer.write(transform(frame))
    finally:
        capture.release()
        writer.release()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate light/heavy degraded video samples.")
    parser.add_argument(
        "--input-dir",
        default="data/videos",
        help="Directory containing source videos.",
    )
    parser.add_argument(
        "--light-dir",
        default="data/videos/light_degraded",
        help="Output directory for lightly degraded videos.",
    )
    parser.add_argument(
        "--heavy-dir",
        default="data/videos/heavy_degraded",
        help="Output directory for heavily degraded videos.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    input_dir = (project_root / args.input_dir).resolve()
    light_dir = (project_root / args.light_dir).resolve()
    heavy_dir = (project_root / args.heavy_dir).resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    videos = list(_iter_videos(input_dir))
    if not videos:
        print(f"No videos found in {input_dir}")
        return

    for video_path in videos:
        light_output = light_dir / f"{video_path.stem}_light{video_path.suffix}"
        heavy_output = heavy_dir / f"{video_path.stem}_heavy{video_path.suffix}"
        print(f"[light] {video_path.name} -> {light_output.name}")
        process_video(video_path, light_output, degrade_light)
        print(f"[heavy] {video_path.name} -> {heavy_output.name}")
        process_video(video_path, heavy_output, degrade_heavy)

    print(f"Done. Light samples: {light_dir}")
    print(f"Done. Heavy samples: {heavy_dir}")


if __name__ == "__main__":
    main()
