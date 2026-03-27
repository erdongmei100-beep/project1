"""检测框后处理：区分“局部重复框”和“透视嵌套框”。

这里不使用简单的 IoU/NMS 规则，而是专门针对路侧俯视高速场景做几何判别：
1. 真实重复框（整车框 + 车头局部框）通常共享接地位置，底边中心接近，且小框更靠近大框底部。
2. 透视嵌套（外侧大货车 2D 框包住远处小车）虽然也会出现包含关系，但两者接地点差异大，
   小车底边明显更高、更远，通常不会和大车共用“道路接触点”。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DuplicateFilterDecision:
    """记录一次包含框判定的中间量，便于后续调参与调试。"""

    keep_small_box: bool
    containment_ratio: float
    area_ratio: float
    center_x_gap_ratio: float
    bottom_gap_ratio: float
    height_ratio: float
    vertical_anchor_ratio: float
    aspect_similarity: float
    duplicate_score: float
    perspective_score: float


def _ensure_detection_array(detections) -> np.ndarray:
    """把检测结果统一成 Nx6/Nx7 的 numpy 数组。

    支持：
    - Ultralytics Boxes
    - numpy.ndarray
    - list[list[float]]
    """
    if detections is None:
        return np.empty((0, 6), dtype=np.float32)

    if hasattr(detections, "data"):
        data = detections.data
    else:
        data = detections

    array = np.asarray(data, dtype=np.float32)
    if array.size == 0:
        width = data.shape[-1] if hasattr(data, "shape") and len(data.shape) >= 2 else 6
        return np.empty((0, width), dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    return array


def _intersection_area(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _box_area(box: np.ndarray) -> float:
    return max(0.0, float(box[2] - box[0])) * max(0.0, float(box[3] - box[1]))


def _bottom_center(box: np.ndarray) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, float(box[3]))


def _aspect_ratio(box: np.ndarray) -> float:
    width = max(float(box[2] - box[0]), 1e-6)
    height = max(float(box[3] - box[1]), 1e-6)
    return width / height


def _box_height(box: np.ndarray) -> float:
    return max(float(box[3] - box[1]), 1e-6)


def _box_width(box: np.ndarray) -> float:
    return max(float(box[2] - box[0]), 1e-6)


def find_merged_box_indices(
    detections,
    *,
    same_class_only: bool = True,
) -> np.ndarray:
    """Find oversized boxes that likely merge two adjacent vehicles into one detection."""

    data = _ensure_detection_array(detections)
    if len(data) <= 2:
        return np.empty((0,), dtype=int)

    merged: set[int] = set()
    for large_idx, large in enumerate(data):
        large_box = large[:4]
        large_area = _box_area(large_box)
        large_width = _box_width(large_box)
        large_height = _box_height(large_box)
        if large_area <= 1.0:
            continue

        child_centers_x: list[float] = []
        child_bottoms: list[float] = []
        child_widths: list[float] = []
        child_areas: list[float] = []

        for small_idx, small in enumerate(data):
            if small_idx == large_idx:
                continue
            if same_class_only and int(large[-1]) != int(small[-1]):
                continue

            small_box = small[:4]
            small_area = _box_area(small_box)
            if small_area <= 1.0 or small_area >= large_area * 0.92:
                continue

            overlap_ratio = _intersection_area(large_box, small_box) / small_area
            if overlap_ratio < 0.60:
                continue

            child_cx, child_bottom = _bottom_center(small_box)
            child_centers_x.append(child_cx)
            child_bottoms.append(child_bottom)
            child_widths.append(_box_width(small_box))
            child_areas.append(small_area)

        if len(child_centers_x) < 2:
            continue

        horizontal_separation_ratio = (max(child_centers_x) - min(child_centers_x)) / max(large_width, 1e-6)
        bottom_alignment_ratio = (max(child_bottoms) - min(child_bottoms)) / max(large_height, 1e-6)
        width_expansion_ratio = large_width / max(max(child_widths), 1e-6)
        child_area_ratio = sum(child_areas) / max(large_area, 1e-6)

        if (
            horizontal_separation_ratio >= 0.30
            and bottom_alignment_ratio <= 0.18
            and width_expansion_ratio >= 1.35
            and child_area_ratio >= 0.40
        ):
            merged.add(large_idx)

    return np.asarray(sorted(merged), dtype=int)


def _evaluate_pair(
    large_box: np.ndarray,
    small_box: np.ndarray,
    large_score: float,
    small_score: float,
) -> DuplicateFilterDecision:
    """对“包含关系”候选框做业务判别。

    duplicate_score 越高，越像同一辆大车被拆成“整车框 + 车头局部框”。
    perspective_score 越高，越像透视重叠造成的“远处小车被大车 2D 框包住”。
    """

    large_area = max(_box_area(large_box), 1.0)
    small_area = max(_box_area(small_box), 1.0)
    inter = _intersection_area(large_box, small_box)
    containment_ratio = inter / small_area
    area_ratio = large_area / small_area

    large_w = _box_width(large_box)
    large_h = _box_height(large_box)
    small_h = _box_height(small_box)
    small_cx, small_bottom = _bottom_center(small_box)
    large_cx, large_bottom = _bottom_center(large_box)

    center_x_gap_ratio = abs(small_cx - large_cx) / large_w
    bottom_gap_ratio = abs(small_bottom - large_bottom) / large_h
    height_ratio = small_h / large_h
    vertical_anchor_ratio = (small_bottom - float(large_box[1])) / large_h

    large_ar = _aspect_ratio(large_box)
    small_ar = _aspect_ratio(small_box)
    aspect_similarity = 1.0 / (1.0 + abs(np.log((small_ar + 1e-6) / (large_ar + 1e-6))))

    # 重复框信号：
    # 1. 小框几乎被完全包含
    # 2. 底边中心接近，说明接地点一致
    # 3. 小框贴近大框底部，而不是悬在上半部分
    duplicate_score = 0.0
    duplicate_score += 0.38 * containment_ratio
    duplicate_score += 0.22 * max(0.0, 1.0 - center_x_gap_ratio / 0.20)
    duplicate_score += 0.22 * max(0.0, 1.0 - bottom_gap_ratio / 0.18)
    duplicate_score += 0.10 * max(0.0, min(1.0, (height_ratio - 0.32) / 0.38))
    duplicate_score += 0.08 * aspect_similarity

    # 透视嵌套信号：
    # 1. 小框明显更小
    # 2. 底边高很多，说明是更远处车辆
    # 3. 落在大框的上半部分而不是下缘附近
    perspective_score = 0.0
    perspective_score += 0.42 * max(0.0, min(1.0, (0.36 - height_ratio) / 0.22))
    perspective_score += 0.34 * max(0.0, min(1.0, (bottom_gap_ratio - 0.28) / 0.38))
    perspective_score += 0.16 * max(0.0, min(1.0, (0.62 - vertical_anchor_ratio) / 0.26))
    perspective_score += 0.08 * max(0.0, min(1.0, (center_x_gap_ratio - 0.18) / 0.25))

    # 如果小框分数高于大框，不轻易删除，避免误杀真正目标。
    if small_score > large_score + 0.05:
        perspective_score += 0.10

    keep_small_box = not (
        containment_ratio >= 0.88
        and area_ratio >= 1.8
        and duplicate_score >= 0.55
        and duplicate_score > perspective_score + 0.10
    )

    return DuplicateFilterDecision(
        keep_small_box=keep_small_box,
        containment_ratio=containment_ratio,
        area_ratio=area_ratio,
        center_x_gap_ratio=center_x_gap_ratio,
        bottom_gap_ratio=bottom_gap_ratio,
        height_ratio=height_ratio,
        vertical_anchor_ratio=vertical_anchor_ratio,
        aspect_similarity=aspect_similarity,
        duplicate_score=duplicate_score,
        perspective_score=perspective_score,
    )


def filter_duplicate_box_indices(
    detections,
    *,
    same_class_only: bool = True,
) -> np.ndarray:
    """返回应保留的检测框下标。

    算法核心不是单纯“框包含就删”，而是：
    - 共享底部接地点 + 位于大框底部附近 => 更像同车局部框，删小框
    - 底部高度差大 + 小框在大框上半区 => 更像景深嵌套，保留
    """

    data = _ensure_detection_array(detections)
    if len(data) <= 1:
        return np.arange(len(data), dtype=int)

    score_column = -2 if data.shape[1] >= 6 else 4
    order = np.argsort(-data[:, score_column])
    merged_candidates = set(find_merged_box_indices(data, same_class_only=same_class_only).tolist())
    suppressed: set[int] = set()

    for left_pos, large_idx in enumerate(order):
        if large_idx in suppressed or large_idx in merged_candidates:
            continue

        large = data[large_idx]
        large_box = large[:4]
        large_area = _box_area(large_box)
        if large_area <= 1.0:
            continue

        for small_idx in order[left_pos + 1 :]:
            if small_idx in suppressed:
                continue

            small = data[small_idx]
            if same_class_only and int(large[-1]) != int(small[-1]):
                continue

            small_box = small[:4]
            small_area = _box_area(small_box)
            if small_area <= 1.0 or small_area >= large_area:
                continue

            decision = _evaluate_pair(
                large_box=large_box,
                small_box=small_box,
                large_score=float(large[-2] if data.shape[1] >= 6 else large[4]),
                small_score=float(small[-2] if data.shape[1] >= 6 else small[4]),
            )
            if not decision.keep_small_box:
                suppressed.add(int(small_idx))

    suppressed.update(merged_candidates)

    keep = [idx for idx in range(len(data)) if idx not in suppressed]
    return np.asarray(keep, dtype=int)


def filter_duplicate_boxes(detections, *, same_class_only: bool = True):
    """按输入类型返回去重后的检测结果。

    这是给业务代码直接调用的公开函数，满足用户要求的函数签名。
    """

    keep = filter_duplicate_box_indices(detections, same_class_only=same_class_only)
    if hasattr(detections, "__getitem__"):
        return detections[keep]
    data = _ensure_detection_array(detections)
    return data[keep]
