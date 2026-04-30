import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

import cv2


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


@dataclass
class CaptureSummary:
    video_path: Path
    output_dir: Path
    fps: float
    total_frames: int
    frame_step: int
    saved_count: int


def compute_frame_step(fps: float, frames_per_minute: int) -> int:
    if frames_per_minute <= 0:
        raise ValueError("frames_per_minute must be positive")
    if fps <= 0:
        fps = 30.0
    seconds_per_sample = 60.0 / float(frames_per_minute)
    return max(1, int(round(fps * seconds_per_sample)))


def build_output_name(video_path: Path, frame_idx: int, save_index: int, simple_names: bool) -> str:
    if simple_names:
        return f"{save_index:04d}.jpg"
    return f"{video_path.stem}_frame_{frame_idx:06d}.jpg"


def resolve_video_sources(source: Path) -> List[Path]:
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(
            path for path in source.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        )
    raise FileNotFoundError(f"source not found: {source}")


def extract_fixed_interval_frames(
    video_path: Path,
    output_dir: Path,
    frames_per_minute: int = 30,
    simple_names: bool = False,
    start_index: int = 1,
) -> CaptureSummary:
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"unable to open video: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_step = compute_frame_step(fps, frames_per_minute)

    frame_idx = 0
    saved_count = 0
    save_index = start_index

    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break

        if frame_idx % frame_step == 0:
            save_name = build_output_name(video_path, frame_idx, save_index, simple_names)
            save_path = output_dir / save_name
            cv2.imwrite(str(save_path), frame)
            saved_count += 1
            save_index += 1

        frame_idx += 1

    capture.release()
    return CaptureSummary(
        video_path=video_path,
        output_dir=output_dir,
        fps=fps,
        total_frames=total_frames if total_frames > 0 else frame_idx,
        frame_step=frame_step,
        saved_count=saved_count,
    )


def run_batch(source: Path, output_dir: Path, frames_per_minute: int, simple_names: bool = False) -> List[CaptureSummary]:
    summaries = []
    next_index = 1
    for video_path in resolve_video_sources(source):
        summary = extract_fixed_interval_frames(
            video_path,
            output_dir,
            frames_per_minute=frames_per_minute,
            simple_names=simple_names,
            start_index=next_index,
        )
        summaries.append(summary)
        next_index += summary.saved_count
    return summaries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract video frames at a fixed interval.")
    parser.add_argument("--source", required=True, help="Input video file or directory.")
    parser.add_argument("--out", default="data/capture_interval", help="Directory to save extracted frames.")
    parser.add_argument(
        "--frames-per-minute",
        type=int,
        default=30,
        help="How many frames to sample per minute of video (default: 30).",
    )
    parser.add_argument(
        "--simple-names",
        action="store_true",
        help="Save frames as sequential ASCII names like 0001.jpg, 0002.jpg.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    source = Path(args.source)
    output_dir = Path(args.out)
    summaries = run_batch(
        source,
        output_dir,
        frames_per_minute=args.frames_per_minute,
        simple_names=args.simple_names,
    )

    for summary in summaries:
        print(
            f"{summary.video_path.name}: fps={summary.fps:.2f}, total_frames={summary.total_frames}, "
            f"step={summary.frame_step}, saved={summary.saved_count}"
        )
    print(f"output_dir={output_dir.resolve()}")


if __name__ == "__main__":
    main()
