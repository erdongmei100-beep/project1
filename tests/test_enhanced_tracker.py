import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.dettrack.enhanced_tracker import EnhancedBYTETracker


def make_args():
    return SimpleNamespace(
        track_high_thresh=0.25,
        track_low_thresh=0.1,
        new_track_thresh=0.25,
        track_buffer=30,
        match_thresh=0.8,
        fuse_score=True,
        primary_iou_weight=0.45,
        primary_motion_weight=0.40,
        primary_appearance_weight=0.15,
        fallback_match_thresh=0.72,
        mahalanobis_gate=12.0,
        center_gate_x=1.25,
        center_gate_y=0.55,
        fallback_center_gate_x=2.40,
        fallback_center_gate_y=0.90,
        fallback_appearance_weight=0.25,
        handover_match_thresh=0.78,
        handover_max_frames=12,
        handover_center_gate_x=2.80,
        handover_center_gate_y=1.60,
        handover_appearance_weight=0.18,
        handover_motion_weight=0.82,
    )


def make_boxes(rows):
    return Boxes(np.asarray(rows, dtype=np.float32), orig_shape=(720, 1280))


class EnhancedTrackerTests(unittest.TestCase):
    def test_recover_same_id_after_occlusion_and_large_lateral_jump(self):
        args = make_args()
        baseline = BYTETracker(args=args, frame_rate=30)
        enhanced = EnhancedBYTETracker(args=args, frame_rate=30)

        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        first_det = make_boxes([[100, 100, 160, 160, 0.95, 0]])
        empty_det = make_boxes(np.empty((0, 6), dtype=np.float32))
        reappear_det = make_boxes([[200, 100, 260, 160, 0.93, 0]])

        baseline_first = baseline.update(first_det, frame)
        enhanced_first = enhanced.update(first_det, frame)
        baseline.update(empty_det, frame)
        enhanced.update(empty_det, frame)
        baseline_last = baseline.update(reappear_det, frame)
        enhanced_last = enhanced.update(reappear_det, frame)

        enhanced_first_id = int(enhanced_first[0][4])
        enhanced_last_id = int(enhanced_last[0][4])
        self.assertTrue(len(baseline_last) == 0 or int(baseline_last[0][4]) != int(baseline_first[0][4]))
        self.assertGreater(len(enhanced_last), 0)
        self.assertEqual(enhanced_last_id, enhanced_first_id)

    def test_block_lost_revival_on_detection_reserved_by_active_track(self):
        tracker = EnhancedBYTETracker(args=make_args(), frame_rate=30)
        active_track = tracker.init_track(make_boxes([[200, 100, 260, 170, 0.95, 0]]))[0]
        active_track.tracklet_len = 6
        detection = tracker.init_track(make_boxes([[202, 102, 258, 168, 0.92, 0]]))[0]

        self.assertTrue(tracker._detection_conflicts_with_active_track(detection, [active_track]))
        self.assertEqual(tracker._reactivation_candidate_indices([active_track], [detection]), [])


if __name__ == "__main__":
    unittest.main()

