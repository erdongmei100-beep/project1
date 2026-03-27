"""ROI management utilities."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import cv2
import numpy as np

from src.utils.geometry import point_in_polygon, scale_polygon

Point = Tuple[float, float]


@dataclass
class ROIConfig:
    base_width: float
    base_height: float
    polygon: List[Point]


@dataclass
class ROIStatus:
    polygon: List[Point]
    valid: bool
    reason: str = ""


class ROIManager:
    """Load/track ROI polygons and validate segmentation masks."""

    def __init__(
        self,
        roi_path: Path | str | None = None,
        *,
        min_area_ratio: float = 0.005,
        max_area_ratio: float = 0.4,
        expected_centroid: Tuple[float, float] = (0.55, 0.55),
        stability_ratio: float = 0.25,
        good_streak_thresh: int = 1,
        bad_streak_tolerance: int = 5,
        min_centroid_x_ratio: float = 0.45,
    ) -> None:
        self.roi_path = Path(roi_path) if roi_path is not None else None
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio
        self.expected_centroid = expected_centroid
        self.stability_ratio = stability_ratio
        self.good_streak_thresh = int(good_streak_thresh)
        self.bad_streak_tolerance = int(bad_streak_tolerance)
        self.min_centroid_x_ratio = min_centroid_x_ratio

        self._config: Optional[ROIConfig] = None
        self._scaled_polygon: Optional[List[Point]] = None
        self._current_polygon: List[Point] = []
        self._dynamic_polygon: List[Point] = []
        self._last_valid_polygon: List[Point] = []
        self._last_valid_centroid: Optional[Tuple[float, float]] = None
        self._last_status: Optional[ROIStatus] = None

        self.good_streak = 0
        self.bad_streak = 0
        self.is_active = False

    def load(self) -> None:
        if self.roi_path is None:
            raise RuntimeError("roi_path is not configured for ROIManager")
        data = json.loads(self.roi_path.read_text(encoding="utf-8"))
        base_size = data.get("base_size") or data.get("baseSize")
        if not base_size or len(base_size) != 2:
            raise ValueError("ROI JSON must define base_size as [width, height]")
        polygon = data.get("polygon")
        if not polygon or len(polygon) < 3:
            raise ValueError("ROI JSON must define polygon with >= 3 points")
        points = [(float(x), float(y)) for x, y in polygon]
        self._config = ROIConfig(
            base_width=float(base_size[0]),
            base_height=float(base_size[1]),
            polygon=points,
        )
        self._scaled_polygon = None

    def scale_to_frame(self, frame_size: Tuple[int, int]) -> None:
        if not self._config:
            raise RuntimeError("ROI configuration has not been loaded")
        width, height = frame_size
        sx = width / self._config.base_width
        sy = height / self._config.base_height
        self._scaled_polygon = scale_polygon(self._config.polygon, sx, sy)

    @property
    def polygon(self) -> List[Point]:
        if self.is_active and self._dynamic_polygon:
            return self._dynamic_polygon
        if self._current_polygon:
            return self._current_polygon
        if self._scaled_polygon is not None:
            return self._scaled_polygon
        if not self._config:
            raise RuntimeError("ROI configuration has not been loaded")
        return self._config.polygon

    def point_in_roi(self, point: Point) -> bool:
        polygon = self._dynamic_polygon if (self.is_active and self._dynamic_polygon) else self._current_polygon
        if not polygon:
            polygon = self._scaled_polygon or (self._config.polygon if self._config else [])
        if not polygon:
            return False
        if self._current_polygon and self._last_status and not self._last_status.valid:
            return False
        return point_in_polygon(point, polygon)

    def ensure_ready(self, frame_size: Tuple[int, int]) -> None:
        if self._config is None:
            self.load()
        if self._scaled_polygon is None:
            self.scale_to_frame(frame_size)

    def _mask_to_polygon(self, mask: np.ndarray) -> List[Point]:
        mask_uint8 = mask.astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        largest = max(contours, key=cv2.contourArea)
        pts = largest.reshape(-1, 2)
        return [(float(x), float(y)) for x, y in pts]

    def _centroid(self, polygon: List[Point]) -> Optional[Tuple[float, float]]:
        if not polygon:
            return None
        arr = np.array(polygon, dtype=np.float32)
        m = cv2.moments(arr)
        if m["m00"] == 0:
            return None
        return (float(m["m10"] / m["m00"]), float(m["m01"] / m["m00"]))

    def _ego_covered(self, mask: np.ndarray, frame_size: Tuple[int, int]) -> bool:
        width, height = frame_size
        x = int(width * 0.5)
        y = int(height * 0.95)
        if x < 0 or y < 0 or y >= mask.shape[0] or x >= mask.shape[1]:
            return False
        return bool(mask[y, x])

    def update_from_segmentation(
        self, mask: Optional[np.ndarray], frame_size: Tuple[int, int]
    ) -> ROIStatus:
        width, height = frame_size
        polygon: List[Point] = []
        raw_reason = ""
        raw_valid = False

        if mask is not None:
            if mask.shape[:2] != (height, width):
                mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
                mask = mask.astype(bool)

            polygon = self._mask_to_polygon(mask)

        if polygon:
            centroid = self._centroid(polygon)
            if centroid is None:
                raw_reason = "invalid_centroid"
                raw_valid = False
            else:
                cx, _ = centroid
                if cx < width * self.min_centroid_x_ratio:
                    raw_reason = "centroid_left_side"
                    raw_valid = False
                else:
                    polygon_area = float(cv2.contourArea(np.array(polygon, dtype=np.float32)))
                    if polygon_area < width * height * self.min_area_ratio:
                        raw_reason = "area_too_small"
                        raw_valid = False
                    else:
                        raw_reason = "filters_passed"
                        raw_valid = True
                        self._last_valid_centroid = centroid
        else:
            raw_reason = "no_mask_from_yolo"
            raw_valid = False

        self._current_polygon = polygon

        if raw_valid:
            self.good_streak += 1
            self.bad_streak = 0
            self.is_active = True
            self._dynamic_polygon = list(polygon)
            self._last_valid_polygon = list(polygon)
            reason = raw_reason
            valid = True
        else:
            self.good_streak = 0
            self.bad_streak += 1
            hold_last_valid = (
                bool(self._last_valid_polygon)
                and self.bad_streak <= self.bad_streak_tolerance
            )
            if hold_last_valid:
                # 车道分割在路侧视角下容易被大车遮挡几帧；短时失败时继续沿用上一帧
                # 的有效 ROI，可避免事件被硬切成多段。
                self.is_active = True
                self._dynamic_polygon = list(self._last_valid_polygon)
                reason = f"holding_last_valid:{raw_reason}"
                valid = True
            else:
                self.is_active = False
                self._dynamic_polygon = []
                reason = raw_reason
                valid = False

        status_polygon = self._dynamic_polygon if self.is_active else []
        status = ROIStatus(polygon=status_polygon, valid=valid, reason=reason)
        self._last_status = status
        return status

    @property
    def status(self) -> ROIStatus:
        if self._last_status is not None:
            return self._last_status
        return ROIStatus(polygon=[], valid=False, reason="uninitialized")

