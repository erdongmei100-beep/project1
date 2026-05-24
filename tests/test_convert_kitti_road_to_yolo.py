import sys
from pathlib import Path
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.convert_kitti_road_to_yolo import (  # noqa: E402
    extract_kitti_road_mask,
    mask_to_yolo_segments,
    parse_kitti_image_key,
    parse_kitti_road_gt_key,
)


class ConvertKittiRoadToYoloTests(unittest.TestCase):
    def test_extract_kitti_road_mask_uses_magenta_road_pixels_only(self):
        gt_rgb = np.zeros((6, 8, 3), dtype=np.uint8)
        gt_rgb[:, :] = (255, 0, 0)
        gt_rgb[2:5, 1:6] = (255, 0, 255)
        gt_rgb[0, 0] = (0, 0, 0)

        mask = extract_kitti_road_mask(gt_rgb)

        self.assertEqual(mask.dtype, np.uint8)
        self.assertEqual(int(mask.sum()), 15)
        self.assertEqual(mask[0, 0], 0)
        self.assertEqual(mask[3, 3], 1)

    def test_mask_to_yolo_segments_returns_normalized_polygon(self):
        mask = np.zeros((20, 30), dtype=np.uint8)
        mask[5:16, 7:22] = 1

        segments = mask_to_yolo_segments(mask, class_id=0, min_area=10, epsilon_ratio=0.001)

        self.assertEqual(len(segments), 1)
        parts = segments[0].split()
        self.assertEqual(parts[0], "0")
        coords = [float(value) for value in parts[1:]]
        self.assertGreaterEqual(len(coords), 8)
        self.assertEqual(len(coords) % 2, 0)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in coords))

    def test_parse_kitti_keys_match_image_and_road_ground_truth(self):
        self.assertEqual(parse_kitti_image_key("um_000014.png"), ("um", "000014"))
        self.assertEqual(parse_kitti_image_key("umm_000032.png"), ("umm", "000032"))
        self.assertEqual(parse_kitti_road_gt_key("uu_road_000097.png"), ("uu", "000097"))
        self.assertIsNone(parse_kitti_road_gt_key("um_lane_000014.png"))


if __name__ == "__main__":
    unittest.main()
