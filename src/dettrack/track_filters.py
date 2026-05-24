"""Track-level filters for persistent non-vehicle false positives."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Mapping, Tuple

import numpy as np


@dataclass(frozen=True)
class StaticPseudoTrackFilterConfig:
    enabled: bool = True
    history_frames: int = 30
    min_frames: int = 8
    edge_margin_ratio: float = 0.03
    suspect_min_height_ratio: float = 0.25
    suspect_max_aspect_ratio: float = 0.55
    min_edge_presence_ratio: float = 0.70
    max_center_span_ratio: float = 0.02
    max_area_cv: float = 0.08

    @classmethod
    def from_dict(cls, cfg: Mapping[str, object] | None) -> "StaticPseudoTrackFilterConfig":
        cfg = dict(cfg or {})
        return cls(
            enabled=bool(cfg.get("enable", True)),
            history_frames=int(cfg.get("history_frames", cls.history_frames)),
            min_frames=int(cfg.get("min_frames", cls.min_frames)),
            edge_margin_ratio=float(cfg.get("edge_margin_ratio", cls.edge_margin_ratio)),
            suspect_min_height_ratio=float(cfg.get("suspect_min_height_ratio", cls.suspect_min_height_ratio)),
            suspect_max_aspect_ratio=float(cfg.get("suspect_max_aspect_ratio", cls.suspect_max_aspect_ratio)),
            min_edge_presence_ratio=float(cfg.get("min_edge_presence_ratio", cls.min_edge_presence_ratio)),
            max_center_span_ratio=float(cfg.get("max_center_span_ratio", cls.max_center_span_ratio)),
            max_area_cv=float(cfg.get("max_area_cv", cls.max_area_cv)),
        )


@dataclass(frozen=True)
class _TrackObservation:
    center_x: float
    center_y: float
    area: float
    edge_suspect: bool


class StaticPseudoTrackFilter:
    """Suppress edge-bound tracks that behave like fixed vehicle parts."""

    def __init__(self, config: StaticPseudoTrackFilterConfig | None = None) -> None:
        self.config = config or StaticPseudoTrackFilterConfig()
        self._history: dict[int, Deque[_TrackObservation]] = {}
        self._suppressed: set[int] = set()

    def update_and_should_suppress(
        self,
        *,
        track_id: int,
        bbox: Tuple[float, float, float, float],
        frame_size: Tuple[int, int],
    ) -> bool:
        if not self.config.enabled:
            return False
        if track_id in self._suppressed:
            return True

        observation = self._make_observation(bbox, frame_size)
        history = self._history.setdefault(
            int(track_id),
            deque(maxlen=max(self.config.history_frames, self.config.min_frames)),
        )
        history.append(observation)
        if len(history) < self.config.min_frames:
            return False

        if self._is_static_false_track(history, frame_size):
            self._suppressed.add(int(track_id))
            return True
        return False

    def _make_observation(
        self,
        bbox: Tuple[float, float, float, float],
        frame_size: Tuple[int, int],
    ) -> _TrackObservation:
        frame_w, frame_h = max(float(frame_size[0]), 1.0), max(float(frame_size[1]), 1.0)
        x1, y1, x2, y2 = [float(v) for v in bbox]
        box_w = max(x2 - x1, 1e-6)
        box_h = max(y2 - y1, 1e-6)
        margin_x = frame_w * self.config.edge_margin_ratio
        touches_side = x1 <= margin_x or x2 >= frame_w - margin_x
        edge_suspect = (
            touches_side
            and box_h / frame_h >= self.config.suspect_min_height_ratio
            and box_w / box_h <= self.config.suspect_max_aspect_ratio
        )
        return _TrackObservation(
            center_x=(x1 + x2) * 0.5,
            center_y=(y1 + y2) * 0.5,
            area=box_w * box_h,
            edge_suspect=edge_suspect,
        )

    def _is_static_false_track(
        self,
        history: Deque[_TrackObservation],
        frame_size: Tuple[int, int],
    ) -> bool:
        frame_w, frame_h = max(float(frame_size[0]), 1.0), max(float(frame_size[1]), 1.0)
        diag = float(np.hypot(frame_w, frame_h))
        edge_ratio = sum(1 for item in history if item.edge_suspect) / len(history)
        if edge_ratio < self.config.min_edge_presence_ratio:
            return False

        centers = np.asarray([(item.center_x, item.center_y) for item in history], dtype=np.float32)
        areas = np.asarray([item.area for item in history], dtype=np.float32)
        center_span = float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0))) / max(diag, 1.0)
        area_mean = max(float(areas.mean()), 1e-6)
        area_cv = float(areas.std() / area_mean)

        return center_span <= self.config.max_center_span_ratio and area_cv <= self.config.max_area_cv
