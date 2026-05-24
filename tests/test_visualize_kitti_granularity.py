import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.visualize_kitti_granularity import (  # noqa: E402
    overlay_boundaries,
    select_pair_visual_check_cases,
    select_visual_check_cases,
)


class VisualizeKittiGranularityTests(unittest.TestCase):
    def test_select_visual_check_cases_picks_best_worst_and_neutral(self):
        metrics = pd.DataFrame(
            [
                {"image_id": "a", "low_hd95": 60.0, "high_hd95": 20.0, "low_boundary_iou": 0.2, "high_boundary_iou": 0.5},
                {"image_id": "b", "low_hd95": 10.0, "high_hd95": 40.0, "low_boundary_iou": 0.5, "high_boundary_iou": 0.2},
                {"image_id": "c", "low_hd95": 20.0, "high_hd95": 21.0, "low_boundary_iou": 0.3, "high_boundary_iou": 0.31},
                {"image_id": "d", "low_hd95": 50.0, "high_hd95": 10.0, "low_boundary_iou": 0.2, "high_boundary_iou": 0.6},
            ]
        )

        cases = select_visual_check_cases(metrics, per_group=1)

        self.assertEqual(cases["best_high"][0], "d")
        self.assertEqual(cases["worst_high"][0], "b")
        self.assertEqual(cases["neutral"][0], "c")

    def test_overlay_boundaries_changes_image_pixels(self):
        image = np.zeros((40, 50, 3), dtype=np.uint8)
        mask = np.zeros((40, 50), dtype=np.uint8)
        mask[10:30, 15:35] = 1

        out = overlay_boundaries(image, {"master": mask})

        self.assertEqual(out.shape, image.shape)
        self.assertGreater(int(out.sum()), 0)

    def test_select_pair_visual_check_cases_compares_mid_and_high(self):
        metrics = pd.DataFrame(
            [
                {
                    "image_id": "a",
                    "area_mid_anchor_hd95": 40.0,
                    "area_high_anchor_hd95": 20.0,
                    "area_mid_anchor_boundary_iou": 0.40,
                    "area_high_anchor_boundary_iou": 0.30,
                },
                {
                    "image_id": "b",
                    "area_mid_anchor_hd95": 20.0,
                    "area_high_anchor_hd95": 45.0,
                    "area_mid_anchor_boundary_iou": 0.60,
                    "area_high_anchor_boundary_iou": 0.20,
                },
                {
                    "image_id": "c",
                    "area_mid_anchor_hd95": 30.0,
                    "area_high_anchor_hd95": 31.0,
                    "area_mid_anchor_boundary_iou": 0.35,
                    "area_high_anchor_boundary_iou": 0.36,
                },
            ]
        )

        cases = select_pair_visual_check_cases(metrics, "area_mid_anchor", "area_high_anchor", per_group=1)

        self.assertEqual(cases["area_mid_anchor_boundary_better"][0], "b")
        self.assertEqual(cases["area_high_anchor_hd95_better"][0], "a")
        self.assertEqual(cases["neutral"][0], "c")


if __name__ == "__main__":
    unittest.main()
