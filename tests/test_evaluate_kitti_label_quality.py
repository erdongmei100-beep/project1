import sys
from pathlib import Path
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.evaluate_kitti_label_quality import (  # noqa: E402
    count_yolo_points,
    evaluate_label_pair,
)


class EvaluateKittiLabelQualityTests(unittest.TestCase):
    def test_count_yolo_points_counts_multiple_segments(self):
        lines = [
            "0 0.1 0.1 0.2 0.1 0.2 0.2",
            "0 0.3 0.3 0.4 0.3 0.4 0.4 0.3 0.4",
        ]

        self.assertEqual(count_yolo_points(lines), 7)

    def test_evaluate_label_pair_reports_iou_and_points(self):
        master = np.zeros((50, 50), dtype=np.uint8)
        variant = np.zeros((50, 50), dtype=np.uint8)
        master[10:40, 10:40] = 1
        variant[12:38, 12:38] = 1

        result = evaluate_label_pair(master, variant, point_count=4)

        self.assertEqual(result.points, 4)
        self.assertLess(result.mask_iou, 1.0)
        self.assertLess(result.boundary_iou, 1.0)
        self.assertGreater(result.hd95, 0.0)


if __name__ == "__main__":
    unittest.main()
