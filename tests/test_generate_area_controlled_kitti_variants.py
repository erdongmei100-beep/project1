import sys
from pathlib import Path
import unittest

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.generate_area_controlled_kitti_variants import (  # noqa: E402
    AreaControlConfig,
    build_area_controlled_candidates,
    select_area_controlled_variants,
)


class GenerateAreaControlledKittiVariantsTests(unittest.TestCase):
    def test_select_area_controlled_variants_prefers_boundary_quality_inside_iou_range(self):
        candidates = [
            {
                "epsilon_ratio": 0.020,
                "points": 5,
                "mask_iou": 0.972,
                "boundary_iou": 0.90,
                "hd95": 6.0,
                "segments": ["low"],
            },
            {
                "epsilon_ratio": 0.010,
                "points": 8,
                "mask_iou": 0.973,
                "boundary_iou": 0.93,
                "hd95": 4.0,
                "segments": ["mid"],
            },
            {
                "epsilon_ratio": 0.004,
                "points": 6,
                "mask_iou": 0.971,
                "boundary_iou": 0.97,
                "hd95": 2.0,
                "segments": ["high"],
            },
        ]

        selected = select_area_controlled_variants(candidates, AreaControlConfig(target_min_iou=0.96, target_max_iou=0.99))

        self.assertEqual(selected["area_low_anchor"]["points"], 5)
        self.assertEqual(selected["area_mid_anchor"]["points"], 8)
        self.assertEqual(selected["area_high_anchor"]["points"], 6)
        self.assertGreater(
            selected["area_high_anchor"]["boundary_iou"],
            selected["area_mid_anchor"]["boundary_iou"],
        )

    def test_build_area_controlled_candidates_returns_valid_iou_candidates(self):
        mask = np.zeros((120, 180), dtype=np.uint8)
        points = np.array(
            [
                [12, 108],
                [32, 92],
                [48, 94],
                [63, 80],
                [86, 83],
                [109, 58],
                [142, 82],
                [168, 110],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [points], 1)

        candidates = build_area_controlled_candidates(
            mask,
            AreaControlConfig(target_min_iou=0.90, target_max_iou=1.0),
        )

        self.assertTrue(candidates)
        self.assertTrue(all(0.90 <= candidate["mask_iou"] <= 1.0 for candidate in candidates))
        self.assertTrue(all(candidate["points"] >= 3 for candidate in candidates))


if __name__ == "__main__":
    unittest.main()
