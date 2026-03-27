"""增强型 ByteTrack 封装。

目标：
1. 针对高速急变道导致的 IoU 失配，增加自适应运动噪声与兜底重关联。
2. 在进入跟踪前，对“整车框 + 局部框”的重复检测做更稳健的业务过滤。

设计原则：
- 尽量复用 Ultralytics 的 BYTETracker/STrack 结构，避免大面积重写第三方逻辑。
- 只把与本业务强相关的策略沉淀到本仓库内，方便持续调参与回归。
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.byte_tracker import BYTETracker, STrack
from ultralytics.trackers.utils import matching
from ultralytics.trackers.utils.kalman_filter import KalmanFilterXYAH


def _get_cfg(args: Any, name: str, default):
    return getattr(args, name, default)


def _to_feature_vector(image: np.ndarray | None, xyxy: np.ndarray | list[float] | tuple[float, ...]) -> np.ndarray | None:
    """提取极简外观向量。

    不引入重型 ReID 模型，只用 HSV 颜色直方图做廉价兜底。
    对高速场景来说它并不完美，但足以在“短暂遮挡 + 重新出现”时提供额外判据。
    """

    if image is None:
        return None

    x1, y1, x2, y2 = [int(round(float(v))) for v in xyxy[:4]]
    h, w = image.shape[:2]
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w))
    y2 = max(0, min(y2, h))
    if x2 <= x1 or y2 <= y1:
        return None

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if norm < 1e-6:
        return None
    return hist / norm


def _appearance_distance(track_feature: np.ndarray | None, det_feature: np.ndarray | None) -> float:
    """返回 [0, 1] 范围的外观代价，数值越小越像同一目标。"""

    if track_feature is None or det_feature is None:
        return 0.5
    cosine = float(np.clip(np.dot(track_feature, det_feature), -1.0, 1.0))
    return float(np.clip((1.0 - cosine) * 0.5, 0.0, 1.0))


def _xyah_to_xywh(xyah: np.ndarray) -> np.ndarray:
    """把 ByteTrack 使用的 xyah 状态转回更直观的 xywh。"""

    width = float(xyah[2]) * float(xyah[3])
    return np.asarray([float(xyah[0]), float(xyah[1]), width, float(xyah[3])], dtype=np.float32)


def _xywh_to_xyxy(xywh: np.ndarray) -> np.ndarray:
    half_w = float(xywh[2]) * 0.5
    half_h = float(xywh[3]) * 0.5
    return np.asarray(
        [
            float(xywh[0]) - half_w,
            float(xywh[1]) - half_h,
            float(xywh[0]) + half_w,
            float(xywh[1]) + half_h,
        ],
        dtype=np.float32,
    )


def _bbox_iou_xywh(box_a: np.ndarray, box_b: np.ndarray) -> float:
    a = _xywh_to_xyxy(box_a)
    b = _xywh_to_xyxy(box_b)
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    denom = area_a + area_b - inter
    if denom <= 1e-6:
        return 0.0
    return inter / denom


class AdaptiveKalmanFilterXYAH(KalmanFilterXYAH):
    """对 x/vx 方向引入更强的可调过程噪声。

    业务动机：
    高速急变道时，车辆横向位移相对纵向更剧烈。原始 ByteTrack 假设近似匀速，过程噪声固定，
    容易导致预测框在横向上“跟不上”真实轨迹。这里对 x 与 vx 的过程噪声做自适应放大。
    """

    def predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        *,
        lateral_scale: float = 1.0,
        size_scale: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        std_pos = [
            self._std_weight_position * mean[3] * lateral_scale,
            self._std_weight_position * mean[3] * size_scale,
            1e-2,
            self._std_weight_position * mean[3] * size_scale,
        ]
        std_vel = [
            self._std_weight_velocity * mean[3] * lateral_scale,
            self._std_weight_velocity * mean[3] * size_scale,
            1e-5,
            self._std_weight_velocity * mean[3] * size_scale,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        predicted_mean = np.dot(mean, self._motion_mat.T)
        predicted_covariance = np.linalg.multi_dot(
            (self._motion_mat, covariance, self._motion_mat.T)
        ) + motion_cov
        return predicted_mean, predicted_covariance

    def multi_predict(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        lateral_scales: np.ndarray | None = None,
        size_scales: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if lateral_scales is None:
            lateral_scales = np.ones((len(mean),), dtype=np.float32)
        if size_scales is None:
            size_scales = np.ones((len(mean),), dtype=np.float32)

        predicted_mean = mean.copy()
        predicted_covariance = covariance.copy()
        for idx in range(len(mean)):
            predicted_mean[idx], predicted_covariance[idx] = self.predict(
                mean[idx],
                covariance[idx],
                lateral_scale=float(lateral_scales[idx]),
                size_scale=float(size_scales[idx]),
            )
        return predicted_mean, predicted_covariance


class MotionAwareSTrack(STrack):
    """增强版单目标轨迹状态。"""

    shared_kalman = AdaptiveKalmanFilterXYAH()

    def __init__(self, xywh: list[float], score: float, cls: Any, feature: np.ndarray | None = None):
        super().__init__(xywh, score, cls)
        self.smooth_feature: np.ndarray | None = None
        self.latest_feature: np.ndarray | None = None
        self.last_residual_xy = np.zeros((2,), dtype=np.float32)
        self.last_observation_xyah = self.tlwh_to_xyah(self._tlwh)
        self.last_observation_frame = 0
        self.lateral_motion_score = 0.0
        self._feature_momentum = 0.85
        self.update_feature(feature)

    def update_feature(self, feature: np.ndarray | None) -> None:
        if feature is None:
            return
        self.latest_feature = feature.astype(np.float32, copy=True)
        if self.smooth_feature is None:
            self.smooth_feature = self.latest_feature.copy()
            return
        self.smooth_feature = (
            self._feature_momentum * self.smooth_feature + (1.0 - self._feature_momentum) * self.latest_feature
        )
        norm = float(np.linalg.norm(self.smooth_feature))
        if norm > 1e-6:
            self.smooth_feature /= norm

    def motion_risk(self) -> float:
        """用“横向速度 + 最近一次观测残差”评估急变道风险。"""

        if self.mean is None:
            return 0.0
        scale = max(float(self.mean[3]), 1.0)
        velocity_term = abs(float(self.mean[4])) / scale
        residual_term = abs(float(self.last_residual_xy[0])) / scale
        return float(np.clip(1.2 * velocity_term + 2.0 * residual_term, 0.0, 3.0))

    def predict(self):
        if self.mean is None or self.kalman_filter is None:
            return
        mean_state = self.mean.copy()
        if self.state != TrackState.Tracked:
            mean_state[7] = 0
        lateral_scale = 1.0 + self.motion_risk() * 1.6
        size_scale = 1.0 + min(self.motion_risk() * 0.25, 0.6)
        self.mean, self.covariance = self.kalman_filter.predict(
            mean_state,
            self.covariance,
            lateral_scale=lateral_scale,
            size_scale=size_scale,
        )

    @staticmethod
    def multi_predict(stracks: list[MotionAwareSTrack]):
        if len(stracks) <= 0:
            return

        multi_mean = np.asarray([st.mean.copy() for st in stracks])
        multi_covariance = np.asarray([st.covariance for st in stracks])
        lateral_scales = np.ones((len(stracks),), dtype=np.float32)
        size_scales = np.ones((len(stracks),), dtype=np.float32)

        for idx, track in enumerate(stracks):
            if track.state != TrackState.Tracked:
                multi_mean[idx][7] = 0
            risk = track.motion_risk()
            lateral_scales[idx] = 1.0 + risk * 1.6
            size_scales[idx] = 1.0 + min(risk * 0.25, 0.6)

        multi_mean, multi_covariance = MotionAwareSTrack.shared_kalman.multi_predict(
            multi_mean,
            multi_covariance,
            lateral_scales=lateral_scales,
            size_scales=size_scales,
        )
        for idx, (mean, covariance) in enumerate(zip(multi_mean, multi_covariance)):
            stracks[idx].mean = mean
            stracks[idx].covariance = covariance

    def activate(self, kalman_filter: AdaptiveKalmanFilterXYAH, frame_id: int):
        super().activate(kalman_filter, frame_id)
        self.last_observation_xyah = self.convert_coords(self._tlwh)
        self.last_observation_frame = frame_id
        self.last_residual_xy = np.zeros((2,), dtype=np.float32)
        self.lateral_motion_score = 0.0

    def _apply_measurement(self, new_track: MotionAwareSTrack, frame_id: int, *, new_id: bool = False):
        measurement = self.convert_coords(new_track.tlwh)
        predicted_xyah = self.mean[:4].copy() if self.mean is not None else measurement
        innovation = measurement - predicted_xyah
        self.last_residual_xy = innovation[:2].astype(np.float32, copy=True)
        scale = max(float(predicted_xyah[3]), 1.0)
        self.lateral_motion_score = float(np.clip(abs(float(innovation[0])) / scale, 0.0, 3.0))

        self.mean, self.covariance = self.kalman_filter.update(self.mean, self.covariance, measurement)
        self.tracklet_len = 0 if new_id else self.tracklet_len + 1
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()

        self.score = new_track.score
        self.cls = new_track.cls
        self.angle = new_track.angle
        self.idx = new_track.idx
        self.last_observation_xyah = measurement
        self.last_observation_frame = frame_id
        self.update_feature(new_track.smooth_feature)

    def re_activate(self, new_track: MotionAwareSTrack, frame_id: int, new_id: bool = False):
        self._apply_measurement(new_track, frame_id, new_id=new_id)

    def update(self, new_track: MotionAwareSTrack, frame_id: int):
        self._apply_measurement(new_track, frame_id, new_id=False)


class EnhancedBYTETracker(BYTETracker):
    """为高速应急车道场景定制的 ByteTrack 增强版。"""

    def __init__(self, args: SimpleNamespace, frame_rate: int = 30):
        super().__init__(args=args, frame_rate=frame_rate)
        self.primary_iou_weight = float(_get_cfg(args, "primary_iou_weight", 0.45))
        self.primary_motion_weight = float(_get_cfg(args, "primary_motion_weight", 0.40))
        self.primary_appearance_weight = float(_get_cfg(args, "primary_appearance_weight", 0.15))
        self.fallback_match_thresh = float(_get_cfg(args, "fallback_match_thresh", 0.72))
        self.mahalanobis_gate = float(_get_cfg(args, "mahalanobis_gate", 12.0))
        self.center_gate_x = float(_get_cfg(args, "center_gate_x", 1.25))
        self.center_gate_y = float(_get_cfg(args, "center_gate_y", 0.55))
        self.fallback_center_gate_x = float(_get_cfg(args, "fallback_center_gate_x", 2.40))
        self.fallback_center_gate_y = float(_get_cfg(args, "fallback_center_gate_y", 0.90))
        self.fallback_appearance_weight = float(_get_cfg(args, "fallback_appearance_weight", 0.25))
        self.handover_match_thresh = float(_get_cfg(args, "handover_match_thresh", 0.78))
        self.handover_max_frames = int(_get_cfg(args, "handover_max_frames", 12))
        self.handover_center_gate_x = float(_get_cfg(args, "handover_center_gate_x", 2.80))
        self.handover_center_gate_y = float(_get_cfg(args, "handover_center_gate_y", 1.60))
        self.handover_appearance_weight = float(_get_cfg(args, "handover_appearance_weight", 0.18))
        self.handover_motion_weight = float(_get_cfg(args, "handover_motion_weight", 0.82))
        self.stable_track_min_hits = int(_get_cfg(args, "stable_track_min_hits", 4))
        self.revive_conflict_iou = float(_get_cfg(args, "revive_conflict_iou", 0.45))
        self.revive_conflict_center_x = float(_get_cfg(args, "revive_conflict_center_x", 0.55))
        self.revive_conflict_center_y = float(_get_cfg(args, "revive_conflict_center_y", 0.35))
        self.revive_conflict_size_log = float(_get_cfg(args, "revive_conflict_size_log", 0.55))

    def get_kalmanfilter(self) -> AdaptiveKalmanFilterXYAH:
        return AdaptiveKalmanFilterXYAH()

    def init_track(self, results, img: np.ndarray | None = None) -> list[MotionAwareSTrack]:
        if results is None or len(results) == 0:
            return []

        bboxes = results.xywhr if hasattr(results, "xywhr") else results.xywh
        bboxes = np.concatenate([bboxes, np.arange(len(bboxes)).reshape(-1, 1)], axis=-1)
        xyxy_boxes = results.xyxy if hasattr(results, "xyxy") else None

        tracks: list[MotionAwareSTrack] = []
        for idx, (xywh, score, cls) in enumerate(zip(bboxes, results.conf, results.cls)):
            feature = None
            if img is not None and xyxy_boxes is not None:
                feature = _to_feature_vector(img, xyxy_boxes[idx])
            tracks.append(
                MotionAwareSTrack(
                    np.asarray(xywh, dtype=np.float32),
                    float(score),
                    cls,
                    feature=feature,
                )
            )
        return tracks

    def multi_predict(self, tracks: list[MotionAwareSTrack]):
        MotionAwareSTrack.multi_predict(tracks)

    def _motion_distance(self, tracks: list[MotionAwareSTrack], detections: list[MotionAwareSTrack]) -> np.ndarray:
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=np.float32)

        det_measurements = np.asarray([det.convert_coords(det.tlwh) for det in detections], dtype=np.float32)
        cost_matrix = np.ones((len(tracks), len(detections)), dtype=np.float32)

        for row, track in enumerate(tracks):
            if track.mean is None or track.covariance is None:
                continue

            maha = track.kalman_filter.gating_distance(
                track.mean,
                track.covariance,
                det_measurements,
                only_position=True,
                metric="maha",
            )
            adaptive_maha_gate = self.mahalanobis_gate * (1.0 + 0.35 * track.motion_risk())

            track_xywh = track.xywh
            width = max(float(track_xywh[2]), 1.0)
            height = max(float(track_xywh[3]), 1.0)
            cx = float(track_xywh[0])
            cy = float(track_xywh[1])
            x_gate = width * (self.center_gate_x + 0.55 * track.motion_risk())
            y_gate = height * self.center_gate_y

            for col, det in enumerate(detections):
                det_xywh = det.xywh
                dx = abs(float(det_xywh[0]) - cx)
                dy = abs(float(det_xywh[1]) - cy)
                center_cost = min(2.0, 0.5 * (dx / max(x_gate, 1.0) + dy / max(y_gate, 1.0)))
                maha_cost = min(2.0, float(maha[col]) / max(adaptive_maha_gate, 1e-6))
                shape_cost = min(
                    1.0,
                    abs(np.log(max(float(det_xywh[2]), 1.0) / width))
                    + abs(np.log(max(float(det_xywh[3]), 1.0) / height)),
                )
                cost_matrix[row, col] = 0.55 * maha_cost + 0.35 * center_cost + 0.10 * shape_cost
        return cost_matrix

    def _appearance_distance_matrix(
        self,
        tracks: list[MotionAwareSTrack],
        detections: list[MotionAwareSTrack],
    ) -> np.ndarray:
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=np.float32)
        matrix = np.zeros((len(tracks), len(detections)), dtype=np.float32)
        for row, track in enumerate(tracks):
            for col, det in enumerate(detections):
                matrix[row, col] = _appearance_distance(track.smooth_feature, det.smooth_feature)
        return matrix

    def get_dists(self, tracks: list[MotionAwareSTrack], detections: list[MotionAwareSTrack]) -> np.ndarray:
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=np.float32)

        iou_cost = matching.iou_distance(tracks, detections)
        if self.args.fuse_score:
            iou_cost = matching.fuse_score(iou_cost, detections)
        motion_cost = self._motion_distance(tracks, detections)
        appearance_cost = self._appearance_distance_matrix(tracks, detections)

        cost = (
            self.primary_iou_weight * iou_cost
            + self.primary_motion_weight * motion_cost
            + self.primary_appearance_weight * appearance_cost
        )
        return np.clip(cost.astype(np.float32), 0.0, 2.0)

    def _fallback_distance(
        self,
        tracks: list[MotionAwareSTrack],
        detections: list[MotionAwareSTrack],
    ) -> np.ndarray:
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=np.float32)

        det_measurements = np.asarray([det.convert_coords(det.tlwh) for det in detections], dtype=np.float32)
        det_appearance = self._appearance_distance_matrix(tracks, detections)
        cost_matrix = np.full((len(tracks), len(detections)), 1e5, dtype=np.float32)

        for row, track in enumerate(tracks):
            if track.mean is None or track.covariance is None:
                continue

            maha = track.kalman_filter.gating_distance(
                track.mean,
                track.covariance,
                det_measurements,
                only_position=True,
                metric="maha",
            )
            risk = track.motion_risk()
            adaptive_maha_gate = self.mahalanobis_gate * (1.25 + 0.55 * risk)
            track_xywh = track.xywh
            width = max(float(track_xywh[2]), 1.0)
            height = max(float(track_xywh[3]), 1.0)
            x_gate = width * (self.fallback_center_gate_x + 0.60 * risk)
            y_gate = height * self.fallback_center_gate_y

            for col, det in enumerate(detections):
                det_xywh = det.xywh
                dx = abs(float(det_xywh[0]) - float(track_xywh[0]))
                dy = abs(float(det_xywh[1]) - float(track_xywh[1]))

                # 先做硬门控，避免 fallback 过于激进，把旁车吸进来。
                if dx > x_gate or dy > y_gate:
                    continue

                center_cost = 0.5 * (dx / max(x_gate, 1.0) + dy / max(y_gate, 1.0))
                maha_cost = min(2.0, float(maha[col]) / max(adaptive_maha_gate, 1e-6))
                cost_matrix[row, col] = (
                    0.45 * center_cost
                    + 0.30 * maha_cost
                    + self.fallback_appearance_weight * det_appearance[row, col]
                )
        return cost_matrix

    def _handover_distance(
        self,
        tracks: list[MotionAwareSTrack],
        detections: list[MotionAwareSTrack],
    ) -> np.ndarray:
        """为“旧轨迹接管新检测”构建代价矩阵。

        这里不再完全信任 KF 预测，而是更多参考轨迹最后一次被确认时的观测框。
        原因是：你当前视频里的主问题不是持续大机动，而是“短时断追后重新出现”，
        这时最后一次真实观测往往比若干帧后的 KF 预测更稳定。
        """

        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)), dtype=np.float32)

        cost_matrix = np.full((len(tracks), len(detections)), 1e5, dtype=np.float32)
        appearance_cost = self._appearance_distance_matrix(tracks, detections)

        for row, track in enumerate(tracks):
            gap = max(1, int(self.frame_id - max(track.end_frame, track.last_observation_frame)))
            if gap > self.handover_max_frames:
                continue

            ref_xywh = _xyah_to_xywh(track.last_observation_xyah)
            if track.mean is not None:
                predicted_xywh = track.xywh
                # 使用“最后一次真实观测”和“当前预测”做加权，兼顾稳定性与运动趋势。
                ref_xywh = 0.7 * ref_xywh + 0.3 * predicted_xywh

            width = max(float(ref_xywh[2]), 1.0)
            height = max(float(ref_xywh[3]), 1.0)
            risk = track.motion_risk()
            x_gate = width * min(self.handover_center_gate_x + 0.30 * gap + 0.45 * risk, 6.5)
            y_gate = height * min(self.handover_center_gate_y + 0.18 * gap, 4.5)

            for col, det in enumerate(detections):
                det_xywh = det.xywh
                dx = abs(float(det_xywh[0]) - float(ref_xywh[0]))
                dy = abs(float(det_xywh[1]) - float(ref_xywh[1]))
                if dx > x_gate or dy > y_gate:
                    continue

                center_cost = 0.5 * (dx / max(x_gate, 1.0) + dy / max(y_gate, 1.0))
                size_cost = min(
                    1.2,
                    abs(np.log(max(float(det_xywh[2]), 1.0) / width))
                    + abs(np.log(max(float(det_xywh[3]), 1.0) / height)),
                )
                gap_cost = min(1.0, (gap - 1) / max(self.handover_max_frames - 1, 1))
                motion_cost = 0.60 * center_cost + 0.25 * size_cost + 0.15 * gap_cost
                cost_matrix[row, col] = (
                    self.handover_motion_weight * motion_cost
                    + self.handover_appearance_weight * appearance_cost[row, col]
                )
        return cost_matrix

    def _recover_lost_tracks(
        self,
        candidate_tracks: list[MotionAwareSTrack],
        candidate_detections: list[MotionAwareSTrack],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """在新轨迹激活前，用最近 lost 的旧轨迹再做一次接管尝试。"""

        handover_pool = [
            track
            for track in candidate_tracks
            if track.state == TrackState.Lost and (self.frame_id - track.end_frame) <= self.handover_max_frames
        ]
        if not handover_pool or not candidate_detections:
            return [], list(range(len(candidate_tracks))), list(range(len(candidate_detections)))

        dists = self._handover_distance(handover_pool, candidate_detections)
        matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.handover_match_thresh)
        return matches, u_track, u_detection

    def _detection_conflicts_with_active_track(
        self,
        detection: MotionAwareSTrack,
        active_tracks: list[MotionAwareSTrack],
    ) -> bool:
        det_xywh = detection.xywh
        for track in active_tracks:
            if track.tracklet_len < self.stable_track_min_hits:
                continue

            track_xywh = track.xywh
            if _bbox_iou_xywh(track_xywh, det_xywh) >= self.revive_conflict_iou:
                return True

            width = max(float(track_xywh[2]), 1.0)
            height = max(float(track_xywh[3]), 1.0)
            dx = abs(float(det_xywh[0]) - float(track_xywh[0])) / width
            dy = abs(float(det_xywh[1]) - float(track_xywh[1])) / height
            size_gap = abs(np.log(max(float(det_xywh[2]), 1.0) / width)) + abs(
                np.log(max(float(det_xywh[3]), 1.0) / height)
            )
            if (
                dx <= self.revive_conflict_center_x
                and dy <= self.revive_conflict_center_y
                and size_gap <= self.revive_conflict_size_log
            ):
                return True
        return False

    def _reactivation_candidate_indices(
        self,
        active_tracks: list[MotionAwareSTrack],
        detections: list[MotionAwareSTrack],
    ) -> list[int]:
        return [
            idx
            for idx, detection in enumerate(detections)
            if not self._detection_conflicts_with_active_track(detection, active_tracks)
        ]

    def update(self, results, img: np.ndarray | None = None, feats: np.ndarray | None = None) -> np.ndarray:
        """重写 update，插入一次基于运动/外观的兜底匹配。"""

        self.frame_id += 1
        activated_stracks: list[MotionAwareSTrack] = []
        refind_stracks: list[MotionAwareSTrack] = []
        lost_stracks: list[MotionAwareSTrack] = []
        removed_stracks: list[MotionAwareSTrack] = []

        scores = results.conf if results is not None and len(results) else np.empty((0,), dtype=np.float32)
        remain_inds = scores >= self.args.track_high_thresh
        inds_low = scores > self.args.track_low_thresh
        inds_high = scores < self.args.track_high_thresh

        inds_second = inds_low & inds_high
        results_second = results[inds_second] if results is not None else results
        results = results[remain_inds] if results is not None else results

        detections = self.init_track(results, img)
        unconfirmed: list[MotionAwareSTrack] = []
        tracked_stracks: list[MotionAwareSTrack] = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)

        self.multi_predict(tracked_stracks)

        dists = self.get_dists(tracked_stracks, detections)
        matches, u_track, u_detection = matching.linear_assignment(dists, thresh=self.args.match_thresh)

        for itracked, idet in matches:
            track = tracked_stracks[itracked]
            det = detections[idet]
            track.update(det, self.frame_id)
            activated_stracks.append(track)

        # 兜底重关联：当 IoU 因突发横向机动而失效时，再给未匹配轨迹一次机会。
        fallback_tracks = [tracked_stracks[i] for i in u_track]
        fallback_detections = [detections[i] for i in u_detection]
        fallback_dists = self._fallback_distance(fallback_tracks, fallback_detections)
        fb_matches, fb_u_track, fb_u_detection = matching.linear_assignment(
            fallback_dists,
            thresh=self.fallback_match_thresh,
        )
        for itracked, idet in fb_matches:
            track = fallback_tracks[itracked]
            det = fallback_detections[idet]
            track.update(det, self.frame_id)
            activated_stracks.append(track)

        u_track = [u_track[idx] for idx in fb_u_track]
        u_detection = [u_detection[idx] for idx in fb_u_detection]

        detections_second = self.init_track(results_second, img)
        r_tracked_stracks = [tracked_stracks[i] for i in u_track]
        dists_second = 0.70 * matching.iou_distance(r_tracked_stracks, detections_second) + 0.30 * self._motion_distance(
            r_tracked_stracks,
            detections_second,
        )
        matches, u_track, _u_detection_second = matching.linear_assignment(dists_second, thresh=0.65)
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            track.update(det, self.frame_id)
            activated_stracks.append(track)

        for it in u_track:
            track = r_tracked_stracks[it]
            if track.state != TrackState.Lost:
                track.mark_lost()
                lost_stracks.append(track)

        detections = [detections[i] for i in u_detection]
        dists = self.get_dists(unconfirmed, detections)
        matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.75)
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)

        activation_detections = [detections[i] for i in u_detection]
        active_reservations = self.joint_stracks(activated_stracks, refind_stracks)
        reactivation_candidate_indices = self._reactivation_candidate_indices(
            active_reservations,
            activation_detections,
        )
        handover_tracks = [
            track
            for track in self.lost_stracks
            if track.state == TrackState.Lost and (self.frame_id - track.end_frame) <= self.handover_max_frames
        ]
        handover_detections = [activation_detections[i] for i in reactivation_candidate_indices]
        handover_matches, handover_u_track, handover_u_detection = self._recover_lost_tracks(
            handover_tracks,
            handover_detections,
        )
        for itracked, idet in handover_matches:
            track = handover_tracks[itracked]
            det = handover_detections[idet]
            track.re_activate(det, self.frame_id, new_id=False)
            refind_stracks.append(track)

        u_detection = [u_detection[reactivation_candidate_indices[i]] for i in handover_u_detection]

        for inew in u_detection:
            track = detections[inew]
            if track.score < self.args.new_track_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id)
            activated_stracks.append(track)

        for track in self.lost_stracks:
            if self.frame_id - track.end_frame > self.max_time_lost:
                track.mark_removed()
                removed_stracks.append(track)

        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = self.joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = self.joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = self.sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = self.sub_stracks(self.lost_stracks, self.removed_stracks)
        self.tracked_stracks, self.lost_stracks = self.remove_duplicate_stracks(
            self.tracked_stracks,
            self.lost_stracks,
        )
        self.removed_stracks.extend(removed_stracks)
        if len(self.removed_stracks) > 1000:
            self.removed_stracks = self.removed_stracks[-999:]

        return np.asarray([x.result for x in self.tracked_stracks if x.is_activated], dtype=np.float32)

