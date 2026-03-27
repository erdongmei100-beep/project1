import json
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.roi.manager import ROIManager


class ROIManagerTests(unittest.TestCase):
    def test_scaling(self):
        roi_data = {
            "base_size": [100, 100],
            "polygon": [[10, 10], [90, 10], [90, 90], [10, 90]],
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            json.dump(roi_data, tmp)
            tmp_path = Path(tmp.name)
        try:
            manager = ROIManager(tmp_path)
            manager.ensure_ready((200, 200))
            scaled = manager.polygon
            self.assertAlmostEqual(scaled[0][0], 20.0)
            self.assertTrue(manager.point_in_roi((100, 100)))
            self.assertFalse(manager.point_in_roi((10, 10)))
        finally:
            tmp_path.unlink(missing_ok=True)

    def test_update_from_segmentation(self):
        manager = ROIManager()
        mask = np.zeros((200, 200), dtype=bool)
        mask[120:180, 120:180] = True
        status = manager.update_from_segmentation(mask, (200, 200))
        self.assertTrue(status.valid)
        self.assertEqual(status.reason, "filters_passed")
        centroid_point = (150.0, 150.0)
        self.assertTrue(manager.point_in_roi(centroid_point))

    def test_hold_last_valid_roi_on_short_mask_dropout(self):
        manager = ROIManager(bad_streak_tolerance=2)
        mask = np.zeros((200, 200), dtype=bool)
        mask[120:180, 120:180] = True

        first = manager.update_from_segmentation(mask, (200, 200))
        second = manager.update_from_segmentation(None, (200, 200))

        self.assertTrue(first.valid)
        self.assertTrue(second.valid)
        self.assertEqual(second.reason, "holding_last_valid:no_mask_from_yolo")
        self.assertTrue(manager.point_in_roi((150.0, 150.0)))

    def test_roi_invalid_after_dropout_tolerance_expires(self):
        manager = ROIManager(bad_streak_tolerance=1)
        mask = np.zeros((200, 200), dtype=bool)
        mask[120:180, 120:180] = True

        manager.update_from_segmentation(mask, (200, 200))
        held = manager.update_from_segmentation(None, (200, 200))
        dropped = manager.update_from_segmentation(None, (200, 200))

        self.assertTrue(held.valid)
        self.assertFalse(dropped.valid)
        self.assertEqual(dropped.reason, "no_mask_from_yolo")


if __name__ == "__main__":
    unittest.main()
