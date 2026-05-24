import sys
from pathlib import Path
from unittest import mock
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from run import export_events  # noqa: E402
from src.logic.events import FrameOccupancy, OccupancyEvent  # noqa: E402


def make_event() -> OccupancyEvent:
    return OccupancyEvent(
        track_id=23,
        start_frame=10,
        end_frame=20,
        frames=[
            FrameOccupancy(
                frame_idx=10,
                footpoint=(1.0, 2.0),
                bbox=(0.0, 0.0, 4.0, 5.0),
                confidence=0.8,
            )
        ],
    )


class ExportEventsTests(unittest.TestCase):
    def test_export_events_writes_fallback_when_target_csv_is_locked(self):
        with self.subTest("target path raises PermissionError, fallback path is used"):
            output_dir = PROJECT_ROOT / "tests" / "__tmp_export_events"
            output_dir.mkdir(parents=True, exist_ok=True)
            target = output_dir / "locked.csv"
            fallback = output_dir / "locked_unlocked.csv"
            for path in (target, fallback):
                if path.exists():
                    path.unlink()

            original_to_csv = pd.DataFrame.to_csv

            def fake_to_csv(df, path, *args, **kwargs):
                if Path(path) == target:
                    raise PermissionError("locked")
                return original_to_csv(df, path, *args, **kwargs)

            with mock.patch.object(pd.DataFrame, "to_csv", new=fake_to_csv):
                actual_path = export_events([make_event()], target, fps=10.0)

            self.assertEqual(actual_path, fallback)
            self.assertTrue(fallback.exists())
            self.assertFalse(target.exists())
            fallback.unlink()
            output_dir.rmdir()


if __name__ == "__main__":
    unittest.main()
