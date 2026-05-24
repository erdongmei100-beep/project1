import sys
from pathlib import Path
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.dettrack.detection_filters import (  # noqa: E402
    DetectionFilterConfig,
    filter_vehicle_detection_indices,
)


class DetectionFilterTests(unittest.TestCase):
    def test_vehicle_whitelist_keeps_only_car_bus_truck(self):
        detections = np.asarray(
            [
                [0, 0, 20, 20, 0.9, 2],  # car
                [0, 0, 20, 20, 0.9, 5],  # bus
                [0, 0, 20, 20, 0.9, 7],  # truck
                [0, 0, 20, 20, 0.9, 3],  # motorcycle
                [0, 0, 20, 20, 0.9, 0],  # person
            ],
            dtype=np.float32,
        )
        cfg = DetectionFilterConfig(class_whitelist=("car", "bus", "truck"))
        keep = filter_vehicle_detection_indices(
            detections,
            names={0: "person", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"},
            frame_shape=(100, 100),
            config=cfg,
        )

        self.assertEqual(keep.tolist(), [0, 1, 2])

    def test_edge_filter_drops_tall_narrow_side_box(self):
        detections = np.asarray(
            [
                [95, 10, 100, 90, 0.95, 2],
                [60, 40, 98, 85, 0.95, 2],
            ],
            dtype=np.float32,
        )
        cfg = DetectionFilterConfig(
            class_whitelist=("car",),
            edge_filter_enabled=True,
            edge_margin_ratio=0.03,
            edge_min_height_ratio=0.25,
            edge_max_aspect_ratio=0.55,
        )
        keep = filter_vehicle_detection_indices(
            detections,
            names={2: "car"},
            frame_shape=(100, 100),
            config=cfg,
        )

        self.assertEqual(keep.tolist(), [1])

    def test_edge_filter_keeps_wide_vehicle_entering_frame(self):
        detections = np.asarray(
            [[70, 40, 100, 80, 0.95, 2]],
            dtype=np.float32,
        )
        cfg = DetectionFilterConfig(
            class_whitelist=("car",),
            edge_filter_enabled=True,
            edge_margin_ratio=0.03,
            edge_min_height_ratio=0.25,
            edge_max_aspect_ratio=0.55,
        )
        keep = filter_vehicle_detection_indices(
            detections,
            names={2: "car"},
            frame_shape=(100, 100),
            config=cfg,
        )

        self.assertEqual(keep.tolist(), [0])


if __name__ == "__main__":
    unittest.main()
