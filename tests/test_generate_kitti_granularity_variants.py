import sys
import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.generate_kitti_granularity_variants import (  # noqa: E402
    VARIANT_CONFIGS,
    generate_variant_segments,
    write_variant_dataset_files,
)


class GenerateKittiGranularityVariantsTests(unittest.TestCase):
    def test_generate_variant_segments_has_monotonic_point_counts(self):
        mask = np.zeros((100, 160), dtype=np.uint8)
        pts = np.array(
            [
                [20, 90],
                [35, 70],
                [52, 68],
                [68, 54],
                [86, 58],
                [104, 40],
                [125, 55],
                [140, 92],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 1)

        low = generate_variant_segments(mask, VARIANT_CONFIGS["low_anchor"])[0]
        mid = generate_variant_segments(mask, VARIANT_CONFIGS["mid_anchor"])[0]
        high = generate_variant_segments(mask, VARIANT_CONFIGS["high_anchor"])[0]

        low_points = (len(low.split()) - 1) // 2
        mid_points = (len(mid.split()) - 1) // 2
        high_points = (len(high.split()) - 1) // 2

        self.assertLessEqual(low_points, mid_points)
        self.assertLessEqual(mid_points, high_points)
        self.assertGreaterEqual(high_points, 3)

    def test_write_variant_dataset_files_creates_yolo_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)

            write_variant_dataset_files(output_root, "low_anchor")

            self.assertTrue((output_root / "low_anchor" / "images").is_dir())
            self.assertTrue((output_root / "low_anchor" / "labels").is_dir())
            self.assertEqual((output_root / "low_anchor" / "classes.txt").read_text(encoding="utf-8").strip(), "road_roi")
            self.assertIn("road_roi", (output_root / "low_anchor" / "data.yaml").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
