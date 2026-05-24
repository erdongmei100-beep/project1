import sys
from pathlib import Path
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from tools.evaluate_events import (  # noqa: E402
    EvalEvent,
    match_events,
    normalize_video_name,
    select_evaluation_video_names,
    summarize_matches,
    temporal_iou,
)


class EvaluateEventsTests(unittest.TestCase):
    def test_temporal_iou_uses_time_overlap(self):
        first = EvalEvent(video_name="0290040", event_id="gt1", start_time_s=2.0, end_time_s=8.0)
        second = EvalEvent(video_name="0290040", event_id="pred1", start_time_s=4.0, end_time_s=10.0)

        self.assertAlmostEqual(temporal_iou(first, second), 4.0 / 8.0)

    def test_match_events_is_one_to_one_by_best_iou(self):
        gt_events = [
            EvalEvent(video_name="0290040", event_id="gt1", start_time_s=2.0, end_time_s=8.0),
            EvalEvent(video_name="0290040", event_id="gt2", start_time_s=13.0, end_time_s=17.0),
        ]
        pred_events = [
            EvalEvent(video_name="0290040", event_id="pred1", start_time_s=2.0, end_time_s=8.0),
            EvalEvent(video_name="0290040", event_id="pred_duplicate", start_time_s=2.5, end_time_s=7.5),
            EvalEvent(video_name="0290040", event_id="pred2", start_time_s=14.0, end_time_s=17.0),
        ]

        result = match_events(gt_events, pred_events, iou_threshold=0.3)

        self.assertEqual(len(result.matches), 2)
        self.assertEqual(len(result.unmatched_gt), 0)
        self.assertEqual(len(result.unmatched_pred), 1)
        self.assertEqual(result.unmatched_pred[0].event_id, "pred_duplicate")

    def test_dense_video_matches_by_gt_coverage_when_iou_is_low(self):
        gt_events = [
            EvalEvent(video_name="0140100", event_id="gt1", start_time_s=0.0, end_time_s=1.0),
            EvalEvent(video_name="0140100", event_id="gt2", start_time_s=2.0, end_time_s=3.0),
            EvalEvent(video_name="0140100", event_id="gt3", start_time_s=4.0, end_time_s=5.0),
            EvalEvent(video_name="0140100", event_id="gt4", start_time_s=10.0, end_time_s=11.0),
        ]
        pred_events = [
            EvalEvent(video_name="0140100", event_id="pred4", start_time_s=10.1, end_time_s=14.0),
        ]

        result = match_events(gt_events, pred_events, iou_threshold=0.3)

        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.matches[0].gt.event_id, "gt4")
        self.assertEqual(result.matches[0].pred.event_id, "pred4")
        self.assertEqual(result.matches[0].match_rule, "dense_gt_coverage")
        self.assertEqual(len(result.unmatched_pred), 0)

    def test_dense_video_default_relaxation_accepts_partial_short_event_coverage(self):
        gt_events = [
            EvalEvent(video_name="0140100", event_id="gt1", start_time_s=0.0, end_time_s=1.0),
            EvalEvent(video_name="0140100", event_id="gt2", start_time_s=2.0, end_time_s=3.0),
            EvalEvent(video_name="0140100", event_id="gt3", start_time_s=4.0, end_time_s=5.0),
            EvalEvent(video_name="0140100", event_id="gt4", start_time_s=10.0, end_time_s=11.0),
        ]
        pred_events = [
            EvalEvent(video_name="0140100", event_id="pred4", start_time_s=10.6, end_time_s=13.0),
        ]

        result = match_events(gt_events, pred_events, iou_threshold=0.3)

        self.assertEqual(len(result.matches), 1)
        self.assertEqual(result.matches[0].gt.event_id, "gt4")
        self.assertEqual(result.matches[0].match_rule, "dense_gt_coverage")

    def test_sparse_video_does_not_relax_low_iou_match(self):
        result = match_events(
            [EvalEvent(video_name="0100010", event_id="gt1", start_time_s=10.0, end_time_s=11.0)],
            [EvalEvent(video_name="0100010", event_id="pred1", start_time_s=10.1, end_time_s=14.0)],
            iou_threshold=0.3,
        )

        self.assertEqual(len(result.matches), 0)
        self.assertEqual(len(result.unmatched_gt), 1)
        self.assertEqual(len(result.unmatched_pred), 1)

    def test_summarize_matches_computes_event_metrics(self):
        result = match_events(
            [EvalEvent(video_name="0060070", event_id="gt1", start_time_s=0.0, end_time_s=3.0)],
            [
                EvalEvent(video_name="0060070", event_id="pred1", start_time_s=0.0, end_time_s=3.0),
                EvalEvent(video_name="0060070", event_id="pred_false", start_time_s=10.0, end_time_s=12.0),
            ],
            iou_threshold=0.3,
        )

        summary = summarize_matches(result)

        self.assertEqual(summary["tp"], 1)
        self.assertEqual(summary["fp"], 1)
        self.assertEqual(summary["fn"], 0)
        self.assertAlmostEqual(summary["precision"], 0.5)
        self.assertAlmostEqual(summary["recall"], 1.0)
        self.assertAlmostEqual(summary["f1"], 2 * 0.5 * 1.0 / 1.5)

    def test_normalize_video_name_preserves_required_leading_zeroes(self):
        self.assertEqual(normalize_video_name("290040"), "0290040")
        self.assertEqual(normalize_video_name("0051128.mp4"), "0051128")

    def test_select_evaluation_video_names_excludes_unannotated_outputs_by_default(self):
        selected = select_evaluation_video_names(
            annotation_video_names={"0051118"},
            output_video_names={"0051118", "0051128"},
            include_unannotated_predictions=False,
        )

        self.assertEqual(selected, ["0051118"])


if __name__ == "__main__":
    unittest.main()
