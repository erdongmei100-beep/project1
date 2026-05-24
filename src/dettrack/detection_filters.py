"""Detection-level filters for vehicle tracking."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class DetectionFilterConfig:
    class_filter_enabled: bool = True
    class_whitelist: tuple[str, ...] = ("car", "bus", "truck")
    edge_filter_enabled: bool = True
    edge_margin_ratio: float = 0.03
    edge_min_height_ratio: float = 0.25
    edge_max_aspect_ratio: float = 0.55
    edge_min_confidence: float = 0.45

    @classmethod
    def from_dict(cls, cfg: Mapping[str, object] | None) -> "DetectionFilterConfig":
        cfg = dict(cfg or {})
        edge_cfg = dict(cfg.get("edge_filter") or {})
        whitelist = cfg.get("class_whitelist", cls.class_whitelist)
        if isinstance(whitelist, str):
            whitelist = [whitelist]
        return cls(
            class_filter_enabled=bool(cfg.get("enable_class_whitelist", True)),
            class_whitelist=tuple(str(item).lower() for item in whitelist),
            edge_filter_enabled=bool(edge_cfg.get("enable", True)),
            edge_margin_ratio=float(edge_cfg.get("edge_margin_ratio", cls.edge_margin_ratio)),
            edge_min_height_ratio=float(edge_cfg.get("min_height_ratio", cls.edge_min_height_ratio)),
            edge_max_aspect_ratio=float(edge_cfg.get("max_aspect_ratio", cls.edge_max_aspect_ratio)),
            edge_min_confidence=float(edge_cfg.get("min_confidence", cls.edge_min_confidence)),
        )


def _ensure_detection_array(detections) -> np.ndarray:
    if detections is None:
        return np.empty((0, 6), dtype=np.float32)
    data = detections.data if hasattr(detections, "data") else detections
    array = np.asarray(data, dtype=np.float32)
    if array.size == 0:
        width = data.shape[-1] if hasattr(data, "shape") and len(data.shape) >= 2 else 6
        return np.empty((0, width), dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    return array


def _class_name(cls_id: int, names: Mapping[int, str] | None) -> str | None:
    if not names:
        return None
    name = names.get(int(cls_id))
    return str(name).lower() if name is not None else None


def _frame_size(frame_shape: Sequence[int] | None) -> tuple[float, float]:
    if not frame_shape or len(frame_shape) < 2:
        return 0.0, 0.0
    return float(frame_shape[1]), float(frame_shape[0])


def _is_edge_false_positive_candidate(
    box: np.ndarray,
    score: float,
    frame_shape: Sequence[int] | None,
    config: DetectionFilterConfig,
) -> bool:
    width, height = _frame_size(frame_shape)
    if width <= 0 or height <= 0:
        return False

    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    box_w = max(x2 - x1, 1e-6)
    box_h = max(y2 - y1, 1e-6)
    margin_x = width * config.edge_margin_ratio
    margin_y = height * config.edge_margin_ratio
    touches_side = x1 <= margin_x or x2 >= width - margin_x
    touches_top = y1 <= margin_y
    if not (touches_side or touches_top):
        return False

    height_ratio = box_h / height
    aspect_ratio = box_w / box_h
    if score < config.edge_min_confidence:
        return True
    return (
        touches_side
        and height_ratio >= config.edge_min_height_ratio
        and aspect_ratio <= config.edge_max_aspect_ratio
    )


def filter_vehicle_detection_indices(
    detections,
    *,
    names: Mapping[int, str] | None,
    frame_shape: Sequence[int] | None,
    config: DetectionFilterConfig,
) -> np.ndarray:
    """Return detection indices that should enter the tracker."""

    data = _ensure_detection_array(detections)
    if len(data) == 0:
        return np.empty((0,), dtype=int)

    keep: list[int] = []
    for idx, row in enumerate(data):
        score = float(row[-2] if data.shape[1] >= 6 else row[4])
        cls_id = int(row[-1])
        name = _class_name(cls_id, names)

        if config.class_filter_enabled and name is not None and name not in config.class_whitelist:
            continue
        if config.edge_filter_enabled and _is_edge_false_positive_candidate(row[:4], score, frame_shape, config):
            continue
        keep.append(idx)

    return np.asarray(keep, dtype=int)
