import csv
import sys
import tempfile
from pathlib import Path
import unittest

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.build_kitti_test_scenario_manifest import build_scenario_manifest  # noqa: E402


class BuildKittiTestScenarioManifestTests(unittest.TestCase):
    def test_build_scenario_manifest_writes_rows_and_contact_sheet(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir) / "dataset"
            image_dir = root / "low_anchor" / "images" / "test"
            label_dir = root / "low_anchor" / "labels" / "test"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)

            for stem in ["sample_001", "sample_002"]:
                image = np.zeros((80, 160, 3), dtype=np.uint8)
                image[:, :, 1] = 120
                cv2.imwrite(str(image_dir / f"{stem}.png"), image)
                (label_dir / f"{stem}.txt").write_text(
                    "0 0.100000 0.800000 0.900000 0.800000 0.700000 0.300000 0.300000 0.300000\n",
                    encoding="utf-8",
                )

            output_csv = Path(temp_dir) / "scenario_manifest.csv"
            sheet_dir = Path(temp_dir) / "sheets"

            rows = build_scenario_manifest(
                dataset_root=root,
                variant="low_anchor",
                output_csv=output_csv,
                contact_sheet_dir=sheet_dir,
                overwrite=True,
                columns=2,
                rows_per_sheet=1,
                thumb_width=240,
            )

            self.assertEqual(len(rows), 2)
            with output_csv.open(encoding="utf-8-sig") as f:
                csv_rows = list(csv.DictReader(f))
            self.assertEqual(csv_rows[0]["image_id"], "sample_001")
            self.assertIn("boundary_critical", csv_rows[0])
            self.assertTrue((sheet_dir / "kitti_test_scenario_sheet_001.jpg").exists())


if __name__ == "__main__":
    unittest.main()
