import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.dettrack.track_filters import (  # noqa: E402
    StaticPseudoTrackFilter,
    StaticPseudoTrackFilterConfig,
)


class StaticPseudoTrackFilterTests(unittest.TestCase):
    def test_suppresses_static_tall_edge_track_after_observation_window(self):
        cfg = StaticPseudoTrackFilterConfig(
            enabled=True,
            min_frames=4,
            history_frames=8,
            edge_margin_ratio=0.03,
            suspect_min_height_ratio=0.25,
            suspect_max_aspect_ratio=0.55,
            min_edge_presence_ratio=0.75,
            max_center_span_ratio=0.02,
            max_area_cv=0.05,
        )
        track_filter = StaticPseudoTrackFilter(cfg)

        decisions = [
            track_filter.update_and_should_suppress(
                track_id=10,
                bbox=(96, 10, 100, 90),
                frame_size=(100, 100),
            )
            for _ in range(4)
        ]

        self.assertEqual(decisions[:3], [False, False, False])
        self.assertTrue(decisions[3])

    def test_keeps_moving_edge_track(self):
        cfg = StaticPseudoTrackFilterConfig(
            enabled=True,
            min_frames=4,
            history_frames=8,
            edge_margin_ratio=0.03,
            suspect_min_height_ratio=0.25,
            suspect_max_aspect_ratio=0.55,
            min_edge_presence_ratio=0.75,
            max_center_span_ratio=0.02,
            max_area_cv=0.50,
        )
        track_filter = StaticPseudoTrackFilter(cfg)

        decisions = []
        for offset in (0, 8, 16, 24):
            decisions.append(
                track_filter.update_and_should_suppress(
                    track_id=11,
                    bbox=(96 - offset, 10, 100 - offset, 90),
                    frame_size=(100, 100),
                )
            )

        self.assertEqual(decisions, [False, False, False, False])

    def test_keeps_center_static_vehicle_like_track(self):
        cfg = StaticPseudoTrackFilterConfig(
            enabled=True,
            min_frames=4,
            history_frames=8,
            edge_margin_ratio=0.03,
            suspect_min_height_ratio=0.25,
            suspect_max_aspect_ratio=0.55,
            min_edge_presence_ratio=0.75,
            max_center_span_ratio=0.02,
            max_area_cv=0.05,
        )
        track_filter = StaticPseudoTrackFilter(cfg)

        decisions = [
            track_filter.update_and_should_suppress(
                track_id=12,
                bbox=(30, 30, 70, 75),
                frame_size=(100, 100),
            )
            for _ in range(6)
        ]

        self.assertEqual(decisions, [False] * 6)


if __name__ == "__main__":
    unittest.main()
