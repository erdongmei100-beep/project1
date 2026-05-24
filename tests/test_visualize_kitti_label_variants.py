import csv
import sys
import tempfile
from pathlib import Path
import unittest

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.visualize_kitti_label_variants import (  # noqa: E402
    collect_image_ids_from_manifest,
    overlay_label_boundaries,
)


class VisualizeKittiLabelVariantsTests(unittest.TestCase):
    def test_collect_image_ids_from_manifest_deduplicates_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["group", "image_id"])
                writer.writeheader()
                writer.writerow({"group": "a", "image_id": "um_000001"})
                writer.writerow({"group": "b", "image_id": "um_000002"})
                writer.writerow({"group": "c", "image_id": "um_000001"})

            self.assertEqual(collect_image_ids_from_manifest(path), ["um_000001", "um_000002"])

    def test_overlay_label_boundaries_changes_image(self):
        image = np.zeros((60, 80, 3), dtype=np.uint8)
        mask = np.zeros((60, 80), dtype=np.uint8)
        mask[15:45, 20:60] = 1

        out = overlay_label_boundaries(image, {"master": mask})

        self.assertEqual(out.shape, image.shape)
        self.assertGreater(int(out.sum()), 0)


if __name__ == "__main__":
    unittest.main()
