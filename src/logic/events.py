"""Occupancy event segmentation logic."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass
class FrameOccupancy:
    frame_idx: int
    footpoint: Tuple[float, float]
    bbox: Tuple[float, float, float, float]
    confidence: Optional[float] = None


@dataclass
class OccupancyEvent:
    track_id: int
    start_frame: int
    end_frame: int
    frames: List[FrameOccupancy] = field(default_factory=list)
    best_snapshot_data: Optional[Dict[str, object]] = None
    best_frame_path: Optional[str] = None
    raw_frame_path: Optional[str] = None
    plate_crop_path: Optional[str] = None

    @property
    def duration_frames(self) -> int:
        return self.end_frame - self.start_frame + 1


@dataclass
class _TrackState:
    inside_streak: int = 0
    outside_streak: int = 0
    active: bool = False
    start_frame: Optional[int] = None
    last_inside_frame: Optional[int] = None
    frames: List[FrameOccupancy] = field(default_factory=list)
    max_box_area: float = 0.0
    best_snapshot_data: Optional[Dict[str, object]] = None

    def reset(self) -> None:
        self.inside_streak = 0
        self.outside_streak = 0
        self.active = False
        self.start_frame = None
        self.last_inside_frame = None
        self.frames = []
        self.max_box_area = 0.0
        self.best_snapshot_data = None


@dataclass
class _PendingEvent:
    track_id: int
    start_frame: int
    end_frame: int
    frames: List[FrameOccupancy]
    best_snapshot_data: Optional[Dict[str, object]]
    max_box_area: float
    finalize_after_frame: int

    def to_event(self) -> OccupancyEvent:
        return OccupancyEvent(
            track_id=self.track_id,
            start_frame=self.start_frame,
            end_frame=self.end_frame,
            frames=list(self.frames),
            best_snapshot_data=self.best_snapshot_data,
        )


class EventAccumulator:
    """Track ROI occupancy events based on consecutive frame thresholds."""

    def __init__(
        self,
        min_frames_in: int,
        min_frames_out: int,
        reconnect_window_frames: int = 0,
    ):
        if min_frames_in < 1 or min_frames_out < 1:
            raise ValueError("min_frames_in and min_frames_out must be >= 1")
        self.min_frames_in = min_frames_in
        self.min_frames_out = min_frames_out
        self.reconnect_window_frames = max(int(reconnect_window_frames), 0)
        self._states: Dict[int, _TrackState] = {}
        self._pending: Dict[int, _PendingEvent] = {}
        self._emitted_track_ids: set[int] = set()
        self.completed: List[OccupancyEvent] = []

    def update(
        self, frame_idx: int, track_records: Iterable[dict], *, roi_active: bool = True
    ) -> List[OccupancyEvent]:
        new_events = self._finalize_expired_pending(frame_idx)
        if not roi_active:
            self.completed.extend(new_events)
            return new_events

        present_ids = set()

        for record in track_records:
            track_id = int(record["track_id"])
            inside = bool(record["inside"])
            if inside and track_id in self._pending:
                self._restore_pending(track_id)

            state = self._states.setdefault(track_id, _TrackState())
            present_ids.add(track_id)

            footpoint = tuple(record["footpoint"])  # type: ignore[arg-type]
            bbox = tuple(record["bbox"])  # type: ignore[arg-type]
            confidence = record.get("confidence")

            if inside:
                state.inside_streak += 1
                state.outside_streak = 0
                x1, y1, x2, y2 = bbox
                current_area = max(x2 - x1, 0.0) * max(y2 - y1, 0.0)
                frame_event = FrameOccupancy(
                    frame_idx=frame_idx,
                    footpoint=(float(footpoint[0]), float(footpoint[1])),
                    bbox=(
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]),
                        float(bbox[3]),
                    ),
                    confidence=float(confidence) if confidence is not None else None,
                )
                state.frames.append(frame_event)
                state.last_inside_frame = frame_idx

                if current_area > state.max_box_area:
                    snapshot_frame = record.get("frame")
                    if snapshot_frame is not None:
                        state.max_box_area = current_area
                        state.best_snapshot_data = {
                            "frame": snapshot_frame.copy(),
                            "lane_mask": record.get("lane_mask").copy()
                            if record.get("lane_mask") is not None
                            else None,
                            "roi_polygon": list(record.get("roi_polygon") or []),
                            "track_record": {
                                k: v
                                for k, v in record.items()
                                if k not in {"frame", "lane_mask", "roi_polygon"}
                            },
                        }

                if not state.active and state.inside_streak >= self.min_frames_in:
                    start_index = max(len(state.frames) - self.min_frames_in, 0)
                    state.frames = state.frames[start_index:]
                    state.active = True
                    state.start_frame = state.frames[0].frame_idx
            else:
                state.inside_streak = 0
                if state.active:
                    state.outside_streak += 1
                    if state.outside_streak >= self.min_frames_out:
                        event = self._close_event(track_id, state, frame_idx=frame_idx)
                        if event:
                            new_events.append(event)
                else:
                    state.frames.clear()
                    state.outside_streak = min(state.outside_streak + 1, self.min_frames_out)

        # Handle tracks that were not observed in this frame.
        missing_ids = set(self._states.keys()) - present_ids
        for track_id in list(missing_ids):
            state = self._states[track_id]
            if state.active:
                state.outside_streak += 1
                if state.outside_streak >= self.min_frames_out:
                    event = self._close_event(track_id, state, frame_idx=frame_idx)
                    if event:
                        new_events.append(event)
            else:
                del self._states[track_id]

        self.completed.extend(new_events)
        return new_events

    def flush(self) -> List[OccupancyEvent]:
        """Force-close all active events (e.g., on stream end)."""
        remaining: List[OccupancyEvent] = []
        for pending in self._pending.values():
            remaining.append(pending.to_event())
        self._pending.clear()

        for track_id, state in list(self._states.items()):
            if state.active and state.frames:
                event = self._close_event(track_id, state, force=True)
                if event:
                    remaining.append(event)
            else:
                del self._states[track_id]
        self.completed.extend(remaining)
        return remaining

    def _finalize_expired_pending(self, frame_idx: int) -> List[OccupancyEvent]:
        finalized: List[OccupancyEvent] = []
        expired_ids = [
            track_id
            for track_id, pending in self._pending.items()
            if frame_idx > pending.finalize_after_frame
        ]
        for track_id in expired_ids:
            event = self._pending.pop(track_id).to_event()
            event = self._accept_event(event)
            if event is not None:
                finalized.append(event)
        return finalized

    def _restore_pending(self, track_id: int) -> None:
        pending = self._pending.pop(track_id, None)
        if pending is None:
            return
        self._states[track_id] = _TrackState(
            inside_streak=0,
            outside_streak=0,
            active=True,
            start_frame=pending.start_frame,
            last_inside_frame=pending.end_frame,
            frames=list(pending.frames),
            max_box_area=pending.max_box_area,
            best_snapshot_data=pending.best_snapshot_data,
        )

    def _close_event(
        self,
        track_id: int,
        state: _TrackState,
        *,
        frame_idx: Optional[int] = None,
        force: bool = False,
    ) -> Optional[OccupancyEvent]:
        if not state.frames:
            state.reset()
            self._states[track_id] = _TrackState()
            return None

        start_frame = state.start_frame if state.start_frame is not None else state.frames[0].frame_idx
        end_frame = (
            state.last_inside_frame
            if state.last_inside_frame is not None
            else state.frames[-1].frame_idx
        )
        event = OccupancyEvent(
            track_id=track_id,
            start_frame=start_frame,
            end_frame=end_frame,
            frames=list(state.frames),
            best_snapshot_data=state.best_snapshot_data,
        )
        self._states[track_id] = _TrackState()
        if force or self.reconnect_window_frames <= 0 or frame_idx is None:
            return self._accept_event(event)

        self._pending[track_id] = _PendingEvent(
            track_id=track_id,
            start_frame=start_frame,
            end_frame=end_frame,
            frames=list(state.frames),
            best_snapshot_data=state.best_snapshot_data,
            max_box_area=state.max_box_area,
            finalize_after_frame=frame_idx + self.reconnect_window_frames,
        )
        return None

    def _accept_event(self, event: OccupancyEvent) -> Optional[OccupancyEvent]:
        if event.track_id in self._emitted_track_ids:
            return None
        self._emitted_track_ids.add(event.track_id)
        return event

