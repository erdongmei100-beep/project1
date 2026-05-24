"""Detection and tracking utilities."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterator, Optional

import torch
from ultralytics import YOLO

from src.dettrack.detection_filters import (
    DetectionFilterConfig,
    filter_vehicle_detection_indices,
)
from src.dettrack.duplicate_filter import filter_duplicate_box_indices
from src.dettrack.enhanced_tracker import EnhancedBYTETracker
from src.utils.config import load_config


class DetectorTracker:
    """Thin wrapper around Ultralytics YOLO tracking interface."""

    def __init__(
        self,
        weights: Path | str,
        device: str = "cpu",
        imgsz: int = 640,
        tracker_cfg: Path | str | None = None,
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: int = 1000,
        tracking_options: Optional[Dict[str, object]] = None,
        frame_rate: int = 30,
    ) -> None:
        self.model = YOLO(str(weights))
        self.frame_rate = int(frame_rate) if int(frame_rate) > 0 else 30
        self.tracking_options = dict(tracking_options or {})
        self.implementation = str(
            self.tracking_options.get("implementation", "enhanced_byte")
        ).lower()
        self.duplicate_filter_enabled = bool(self.tracking_options.get("duplicate_filter", True))
        self.duplicate_filter_same_class_only = bool(
            self.tracking_options.get("duplicate_filter_same_class_only", True)
        )
        self.detection_filter_config = DetectionFilterConfig.from_dict(
            self.tracking_options.get("detection_filter")
        )
        self.tracker_cfg = Path(tracker_cfg) if tracker_cfg is not None else None
        self.args: Dict[str, object] = {
            "device": device,
            "imgsz": imgsz,
            "conf": conf,
            "iou": iou,
            "max_det": max_det,
            "stream": True,
            "verbose": False,
        }
        if tracker_cfg is not None:
            self.args["tracker"] = str(tracker_cfg)
        self._enhanced_tracker = None
        if self.implementation != "ultralytics_track":
            tracker_args = self._build_enhanced_tracker_args()
            self._enhanced_tracker = EnhancedBYTETracker(tracker_args, frame_rate=self.frame_rate)

    def _build_enhanced_tracker_args(self) -> SimpleNamespace:
        tracker_args: Dict[str, object] = {
            "tracker_type": "bytetrack",
            "track_high_thresh": 0.25,
            "track_low_thresh": 0.1,
            "new_track_thresh": 0.25,
            "track_buffer": 30,
            "match_thresh": 0.8,
            "fuse_score": True,
        }
        if self.tracker_cfg is not None and self.tracker_cfg.exists():
            tracker_args.update(load_config(self.tracker_cfg))
        enhanced_cfg = dict(self.tracking_options.get("enhanced") or {})
        tracker_args.update(enhanced_cfg)
        return SimpleNamespace(**tracker_args)

    def _filter_result_boxes(self, result):
        if result.boxes is None or len(result.boxes) == 0:
            return result
        names = getattr(result, "names", None) or getattr(self.model, "names", None)
        frame_shape = getattr(result, "orig_shape", None)
        if frame_shape is None and getattr(result, "orig_img", None) is not None:
            frame_shape = result.orig_img.shape[:2]

        keep = filter_vehicle_detection_indices(
            result.boxes.cpu().numpy(),
            names=names,
            frame_shape=frame_shape,
            config=self.detection_filter_config,
        )
        if len(keep) == 0:
            return result[keep]

        filtered = result[keep]
        if not self.duplicate_filter_enabled or filtered.boxes is None or len(filtered.boxes) <= 1:
            return filtered
        duplicate_keep = filter_duplicate_box_indices(
            filtered.boxes.cpu().numpy(),
            same_class_only=self.duplicate_filter_same_class_only,
        )
        if len(duplicate_keep) == len(filtered.boxes):
            return filtered
        return filtered[duplicate_keep]

    def _track_with_enhanced_tracker(self, source: Path | str) -> Iterator:
        assert self._enhanced_tracker is not None
        self._enhanced_tracker.reset()
        predict_args = {k: v for k, v in self.args.items() if k != "tracker"}
        for result in self.model.predict(source=str(source), **predict_args):
            filtered_result = self._filter_result_boxes(result)
            detections = (
                filtered_result.boxes.cpu().numpy()
                if filtered_result.boxes is not None
                else None
            )
            tracks = self._enhanced_tracker.update(detections, filtered_result.orig_img, None)
            if len(tracks) == 0:
                filtered_result.update(boxes=torch.empty((0, 7), dtype=torch.float32))
                yield filtered_result
                continue

            idx = tracks[:, -1].astype(int)
            tracked_result = filtered_result[idx]
            tracked_result.update(boxes=torch.as_tensor(tracks[:, :-1], dtype=torch.float32))
            yield tracked_result

    def track(self, source: Path | str) -> Iterator:
        if self.implementation == "ultralytics_track":
            return self.model.track(source=str(source), **self.args)
        return self._track_with_enhanced_tracker(source)

