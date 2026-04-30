import importlib.util
import sys
import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "tools" / "interval_capture.py"


def load_interval_capture_module(testcase: unittest.TestCase):
    if not SCRIPT_PATH.exists():
        testcase.fail(f"missing script: {SCRIPT_PATH}")
    spec = importlib.util.spec_from_file_location("interval_capture", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        testcase.fail(f"unable to load script: {SCRIPT_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["interval_capture"] = module
    spec.loader.exec_module(module)
    return module


class IntervalCaptureTests(unittest.TestCase):
    def test_compute_frame_step_for_30fps_video(self):
        module = load_interval_capture_module(self)
        self.assertEqual(module.compute_frame_step(30.0, 30), 60)

    def test_extract_fixed_interval_frames_outputs_expected_count(self):
        module = load_interval_capture_module(self)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            video_path = tmp_path / "sample.mp4"
            output_dir = tmp_path / "frames"

            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                30.0,
                (64, 48),
            )
            for idx in range(120):
                frame = np.full((48, 64, 3), idx % 255, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            summary = module.extract_fixed_interval_frames(video_path, output_dir, frames_per_minute=30)

            self.assertEqual(summary.saved_count, 2)
            saved_files = sorted(output_dir.glob("*.jpg"))
            self.assertEqual(len(saved_files), 2)
            self.assertEqual(saved_files[0].name, "sample_frame_000000.jpg")
            self.assertEqual(saved_files[1].name, "sample_frame_000060.jpg")

    def test_extract_fixed_interval_frames_with_simple_names(self):
        module = load_interval_capture_module(self)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            video_path = tmp_path / "sample.mp4"
            output_dir = tmp_path / "frames"

            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                30.0,
                (64, 48),
            )
            for idx in range(120):
                frame = np.full((48, 64, 3), idx % 255, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            summary = module.extract_fixed_interval_frames(
                video_path,
                output_dir,
                frames_per_minute=30,
                simple_names=True,
                start_index=1,
            )

            self.assertEqual(summary.saved_count, 2)
            saved_files = sorted(output_dir.glob("*.jpg"))
            self.assertEqual(len(saved_files), 2)
            self.assertEqual(saved_files[0].name, "0001.jpg")
            self.assertEqual(saved_files[1].name, "0002.jpg")


if __name__ == "__main__":
    unittest.main()
