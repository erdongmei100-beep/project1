import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.logic.events import EventAccumulator


class EventLogicTests(unittest.TestCase):
    def test_event_segmentation(self):
        acc = EventAccumulator(min_frames_in=2, min_frames_out=1)
        track = {"track_id": 1, "bbox": [0, 0, 2, 2], "footpoint": [1, 2], "inside": True}
        acc.update(0, [track])
        acc.update(1, [track])
        leaving = {"track_id": 1, "bbox": [0, 0, 2, 2], "footpoint": [1, 2], "inside": False}
        events = acc.update(2, [leaving])
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event.track_id, 1)
        self.assertEqual(event.start_frame, 0)
        self.assertEqual(event.end_frame, 1)
        self.assertEqual(event.duration_frames, 2)

    def test_event_reconnects_same_track_after_short_gap(self):
        acc = EventAccumulator(min_frames_in=2, min_frames_out=1, reconnect_window_frames=3)
        inside = {"track_id": 7, "bbox": [0, 0, 2, 2], "footpoint": [1, 2], "inside": True}
        outside = {"track_id": 7, "bbox": [0, 0, 2, 2], "footpoint": [1, 2], "inside": False}

        acc.update(0, [inside])
        acc.update(1, [inside])
        self.assertEqual(acc.update(2, [outside]), [])
        self.assertEqual(acc.update(3, []), [])
        self.assertEqual(acc.update(4, [inside]), [])

        events = acc.flush()
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event.track_id, 7)
        self.assertEqual(event.start_frame, 0)
        self.assertEqual(event.end_frame, 4)

    def test_event_finalizes_after_reconnect_window_expires(self):
        acc = EventAccumulator(min_frames_in=2, min_frames_out=1, reconnect_window_frames=2)
        inside = {"track_id": 9, "bbox": [0, 0, 2, 2], "footpoint": [1, 2], "inside": True}
        outside = {"track_id": 9, "bbox": [0, 0, 2, 2], "footpoint": [1, 2], "inside": False}

        acc.update(0, [inside])
        acc.update(1, [inside])
        self.assertEqual(acc.update(2, [outside]), [])
        events = acc.update(5, [])

        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event.track_id, 9)
        self.assertEqual(event.start_frame, 0)
        self.assertEqual(event.end_frame, 1)

    def test_same_track_id_only_emits_first_event(self):
        acc = EventAccumulator(min_frames_in=2, min_frames_out=1)
        inside = {"track_id": 12, "bbox": [0, 0, 2, 2], "footpoint": [1, 2], "inside": True}
        outside = {"track_id": 12, "bbox": [0, 0, 2, 2], "footpoint": [1, 2], "inside": False}

        acc.update(0, [inside])
        acc.update(1, [inside])
        first_events = acc.update(2, [outside])

        acc.update(10, [inside])
        acc.update(11, [inside])
        second_events = acc.update(12, [outside])

        self.assertEqual(len(first_events), 1)
        self.assertEqual(first_events[0].track_id, 12)
        self.assertEqual(first_events[0].start_frame, 0)
        self.assertEqual(first_events[0].end_frame, 1)
        self.assertEqual(second_events, [])
        self.assertEqual(len(acc.completed), 1)


if __name__ == "__main__":
    unittest.main()
