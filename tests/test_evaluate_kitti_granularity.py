import sys
from pathlib import Path
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.evaluate_kitti_granularity import (  # noqa: E402
    boundary_iou,
    hd95,
    mask_iou,
    parse_variant_runs,
    yolo_segments_to_mask,
)


class EvaluateKittiGranularityTests(unittest.TestCase):
    def test_yolo_segments_to_mask_rasterizes_polygon(self):
        lines = ["0 0.200000 0.200000 0.800000 0.200000 0.800000 0.800000 0.200000 0.800000"]

        mask = yolo_segments_to_mask(lines, height=50, width=100)

        self.assertEqual(mask.shape, (50, 100))
        self.assertGreater(mask.sum(), 0)
        self.assertEqual(mask[25, 50], 1)

    def test_mask_iou_returns_one_for_identical_masks(self):
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[5:15, 5:15] = 1

        self.assertEqual(mask_iou(mask, mask), 1.0)

    def test_boundary_iou_penalizes_shifted_boundary(self):
        gt = np.zeros((50, 50), dtype=np.uint8)
        pred = np.zeros((50, 50), dtype=np.uint8)
        gt[10:40, 10:40] = 1
        pred[12:42, 12:42] = 1

        self.assertLess(boundary_iou(pred, gt, dilation_ratio=0.02), 1.0)
        self.assertEqual(boundary_iou(gt, gt, dilation_ratio=0.02), 1.0)

    def test_hd95_is_zero_for_identical_masks(self):
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[5:15, 5:15] = 1

        self.assertEqual(hd95(mask, mask), 0.0)

    def test_parse_variant_runs_accepts_cli_mapping(self):
        runs = parse_variant_runs("area_low=a.pt,area_high=C:/tmp/b.pt")

        self.assertEqual(set(runs), {"area_low", "area_high"})
        self.assertEqual(str(runs["area_low"]), "a.pt")
        self.assertEqual(str(runs["area_high"]).replace("\\", "/"), "C:/tmp/b.pt")


if __name__ == "__main__":
    unittest.main()
