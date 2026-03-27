import sys
from pathlib import Path
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.dettrack.duplicate_filter import filter_duplicate_box_indices


class DuplicateFilterTests(unittest.TestCase):
    def test_remove_local_partial_duplicate_box(self):
        detections = np.array(
            [
                [100, 120, 320, 420, 0.93, 0],  # 整车框
                [140, 220, 285, 412, 0.81, 0],  # 车头/局部框，应删除
            ],
            dtype=np.float32,
        )

        keep = filter_duplicate_box_indices(detections)
        self.assertEqual(keep.tolist(), [0])

    def test_keep_nested_far_vehicle_under_perspective(self):
        detections = np.array(
            [
                [80, 120, 360, 430, 0.92, 0],   # 外侧近处大车
                [190, 150, 235, 205, 0.88, 0],  # 内侧远处小车，虽然被包含，但应保留
            ],
            dtype=np.float32,
        )

        keep = filter_duplicate_box_indices(detections)
        self.assertEqual(keep.tolist(), [0, 1])


    def test_remove_merged_large_box_covering_two_adjacent_cars(self):
        detections = np.array(
            [
                [100, 120, 420, 310, 0.95, 0],
                [110, 150, 220, 300, 0.90, 0],
                [260, 145, 380, 305, 0.88, 0],
            ],
            dtype=np.float32,
        )

        keep = filter_duplicate_box_indices(detections)
        self.assertEqual(keep.tolist(), [1, 2])


if __name__ == "__main__":
    unittest.main()

