"""Evaluate event-level emergency-lane occupancy results.

The evaluator matches human annotated events with system-predicted events by
temporal IoU, with an optional dense-scene relaxation based on ground-truth
coverage. It intentionally avoids openpyxl so it can run in the current project
environment with only the Python standard library.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from zipfile import ZipFile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANNOTATIONS = PROJECT_ROOT / "docs" / "事件级人工标注表.xlsx"
DEFAULT_OUTPUTS = PROJECT_ROOT / "data" / "outputs"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "docs" / "事件级评估结果_当前版本"
DEFAULT_MODEL_WEIGHTS = PROJECT_ROOT / "weights" / "lane_seg_v3.pt"

XLSX_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "rel": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}

DIFFICULTY_MAP = {
    "0": "normal",
    "1": "night",
    "2": "rain",
    "3": "occlusion",
    "4": "glare",
    "5": "blur",
    "6": "low_quality",
    "7": "congestion_overlap",
    "8": "mixed",
    "9": "other",
}


@dataclass(frozen=True)
class EvalEvent:
    """A single ground-truth or predicted event with a time interval."""

    video_name: str
    event_id: str
    start_time_s: float
    end_time_s: float
    start_frame: Optional[int] = None
    end_frame: Optional[int] = None
    sample_level: str = ""
    difficulty_type: str = ""
    track_id: str = ""
    vehicle_note: str = ""
    annotation_note: str = ""
    source_row: Optional[int] = None
    extra: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EventMatch:
    gt: EvalEvent
    pred: EvalEvent
    iou: float
    gt_coverage: float = 0.0
    pred_coverage: float = 0.0
    match_rule: str = "strict_iou"
    start_error_s: float = 0.0
    end_error_s: float = 0.0


@dataclass(frozen=True)
class MatchResult:
    matches: List[EventMatch]
    unmatched_gt: List[EvalEvent]
    unmatched_pred: List[EvalEvent]
    matching_mode: str = "strict"
    dense_adjacent_pairs: int = 0


def normalize_video_name(value: object) -> str:
    """Normalize Excel/user video IDs to the seven-digit project name."""

    text = str(value or "").strip()
    if not text:
        return ""
    if text.lower().endswith(".mp4"):
        text = Path(text).stem
    if re.fullmatch(r"\d+(?:\.0+)?", text):
        text = str(int(float(text)))
    digits = "".join(ch for ch in text if ch.isdigit())
    if not digits:
        return ""
    if len(digits) < 7:
        return digits.zfill(7)
    if len(digits) > 7:
        return digits[-7:]
    return digits


def infer_sample_level(video_name: str) -> str:
    if len(video_name) == 7 and video_name.isdigit():
        return "hard" if video_name[3] == "1" else "normal"
    return ""


def infer_difficulty_type(video_name: str) -> str:
    if len(video_name) == 7 and video_name.isdigit():
        return DIFFICULTY_MAP.get(video_name[6], "other")
    return ""


def temporal_iou(first: EvalEvent, second: EvalEvent) -> float:
    """Return IoU between two event time intervals."""

    return _event_overlap_metrics(first, second)["iou"]


def _event_bounds(event: EvalEvent) -> Tuple[float, float]:
    return tuple(sorted((event.start_time_s, event.end_time_s)))  # type: ignore[return-value]


def _event_overlap_metrics(gt_event: EvalEvent, pred_event: EvalEvent) -> Dict[str, float]:
    """Return overlap metrics between one annotation event and one prediction."""

    first_start, first_end = _event_bounds(gt_event)
    second_start, second_end = _event_bounds(pred_event)
    intersection = max(0.0, min(first_end, second_end) - max(first_start, second_start))
    union = max(first_end, second_end) - min(first_start, second_start)
    gt_duration = max(first_end - first_start, 0.0)
    pred_duration = max(second_end - second_start, 0.0)
    return {
        "intersection": intersection,
        "iou": intersection / union if union > 0 else 0.0,
        "gt_coverage": intersection / gt_duration if gt_duration > 0 else 0.0,
        "pred_coverage": intersection / pred_duration if pred_duration > 0 else 0.0,
        "start_error_s": second_start - first_start,
        "end_error_s": second_end - first_end,
    }


def dense_adjacent_pair_count(gt_events: Sequence[EvalEvent], gap_seconds: float) -> int:
    """Count adjacent annotation pairs whose gap is short enough to be dense."""

    ordered = sorted(gt_events, key=lambda event: _event_bounds(event)[0])
    dense_pairs = 0
    for current, following in zip(ordered, ordered[1:]):
        current_end = _event_bounds(current)[1]
        following_start = _event_bounds(following)[0]
        if following_start - current_end <= gap_seconds:
            dense_pairs += 1
    return dense_pairs


def is_dense_event_sequence(
    gt_events: Sequence[EvalEvent],
    *,
    gap_seconds: float = 1.0,
    min_pairs: int = 2,
    min_events: int = 4,
) -> bool:
    """Return whether a video should use dense-scene relaxed matching."""

    if len(gt_events) < min_events:
        return False
    return dense_adjacent_pair_count(gt_events, gap_seconds) >= min_pairs


def _candidate_match_rule(
    metrics: Dict[str, float],
    *,
    iou_threshold: float,
    dense_mode: bool,
    gt_coverage_threshold: float,
) -> Optional[str]:
    if metrics["iou"] >= iou_threshold:
        return "strict_iou"
    if dense_mode and metrics["gt_coverage"] >= gt_coverage_threshold:
        return "dense_gt_coverage"
    return None


def _candidate_sort_key(candidate: Tuple[str, Dict[str, float], int, int]) -> Tuple[float, float, float, float, float, float]:
    rule, metrics, _gt_index, _pred_index = candidate
    priority = 2.0 if rule == "strict_iou" else 1.0
    score = metrics["iou"] if rule == "strict_iou" else metrics["gt_coverage"]
    return (
        priority,
        score,
        metrics["iou"],
        metrics["gt_coverage"],
        metrics["pred_coverage"],
        -abs(metrics["start_error_s"]) - abs(metrics["end_error_s"]),
    )


def match_events(
    gt_events: Sequence[EvalEvent],
    pred_events: Sequence[EvalEvent],
    *,
    iou_threshold: float,
    dense_mode: Optional[bool] = None,
    dense_gap_seconds: float = 1.0,
    dense_min_pairs: int = 2,
    dense_min_events: int = 4,
    gt_coverage_threshold: float = 0.3,
) -> MatchResult:
    """Greedily match events one-to-one.

    Normal videos use strict temporal IoU. Dense videos additionally allow a
    prediction to match when it covers enough of the annotated event, which
    avoids treating boundary-tail errors as full false negatives.
    """

    dense_pairs = dense_adjacent_pair_count(gt_events, dense_gap_seconds)
    use_dense_mode = (
        is_dense_event_sequence(
            gt_events,
            gap_seconds=dense_gap_seconds,
            min_pairs=dense_min_pairs,
            min_events=dense_min_events,
        )
        if dense_mode is None
        else dense_mode
    )
    candidates: List[Tuple[str, Dict[str, float], int, int]] = []
    for gt_index, gt_event in enumerate(gt_events):
        for pred_index, pred_event in enumerate(pred_events):
            if gt_event.video_name != pred_event.video_name:
                continue
            metrics = _event_overlap_metrics(gt_event, pred_event)
            rule = _candidate_match_rule(
                metrics,
                iou_threshold=iou_threshold,
                dense_mode=use_dense_mode,
                gt_coverage_threshold=gt_coverage_threshold,
            )
            if rule:
                candidates.append((rule, metrics, gt_index, pred_index))

    candidates.sort(key=_candidate_sort_key, reverse=True)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    matches: List[EventMatch] = []
    for rule, metrics, gt_index, pred_index in candidates:
        if gt_index in matched_gt or pred_index in matched_pred:
            continue
        matched_gt.add(gt_index)
        matched_pred.add(pred_index)
        matches.append(
            EventMatch(
                gt_events[gt_index],
                pred_events[pred_index],
                metrics["iou"],
                gt_coverage=metrics["gt_coverage"],
                pred_coverage=metrics["pred_coverage"],
                match_rule=rule,
                start_error_s=metrics["start_error_s"],
                end_error_s=metrics["end_error_s"],
            )
        )

    unmatched_gt = [event for idx, event in enumerate(gt_events) if idx not in matched_gt]
    unmatched_pred = [event for idx, event in enumerate(pred_events) if idx not in matched_pred]
    return MatchResult(
        matches=matches,
        unmatched_gt=unmatched_gt,
        unmatched_pred=unmatched_pred,
        matching_mode="dense_relaxed" if use_dense_mode else "strict",
        dense_adjacent_pairs=dense_pairs,
    )


def _legacy_temporal_iou(first: EvalEvent, second: EvalEvent) -> float:
    """Deprecated compatibility wrapper for older reasoning notes."""

    first_start, first_end = sorted((first.start_time_s, first.end_time_s))
    second_start, second_end = sorted((second.start_time_s, second.end_time_s))
    intersection = max(0.0, min(first_end, second_end) - max(first_start, second_start))
    union = max(first_end, second_end) - min(first_start, second_start)
    if union <= 0:
        return 0.0
    return intersection / union


def summarize_matches(result: MatchResult) -> Dict[str, float]:
    tp = len(result.matches)
    fp = len(result.unmatched_pred)
    fn = len(result.unmatched_gt)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "gt_count": tp + fn,
        "pred_count": tp + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "event_count_error": (tp + fp) - (tp + fn),
    }


def select_evaluation_video_names(
    *,
    annotation_video_names: Iterable[str],
    output_video_names: Iterable[str],
    include_unannotated_predictions: bool = False,
) -> List[str]:
    """Select videos to evaluate.

    Academic evaluation should be anchored to the annotated test set. Output
    folders not present in the annotation table are ignored by default because
    they are often stale runs from previous filenames or experiments.
    """

    annotated = {normalize_video_name(name) for name in annotation_video_names if normalize_video_name(name)}
    outputs = {normalize_video_name(name) for name in output_video_names if normalize_video_name(name)}
    selected = annotated | outputs if include_unannotated_predictions else annotated
    return sorted(selected)


def _column_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    value = 0
    for char in letters:
        value = value * 26 + ord(char.upper()) - 64
    return value


def _load_shared_strings(zip_file: ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in zip_file.namelist():
        return []
    root = ET.fromstring(zip_file.read("xl/sharedStrings.xml"))
    strings: List[str] = []
    for item in root.findall("main:si", XLSX_NS):
        strings.append("".join(text.text or "" for text in item.findall(".//main:t", XLSX_NS)))
    return strings


def _cell_text(cell: ET.Element, shared_strings: Sequence[str]) -> str:
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return "".join(text.text or "" for text in cell.findall(".//main:t", XLSX_NS))
    value = cell.find("main:v", XLSX_NS)
    if value is None or value.text is None:
        return ""
    text = value.text
    if cell_type == "s" and text:
        return shared_strings[int(text)]
    return text


def read_xlsx_sheet_rows(path: Path, sheet_name: str) -> List[List[str]]:
    """Read rows from a simple xlsx sheet using only stdlib XML parsing."""

    with ZipFile(path) as zip_file:
        shared_strings = _load_shared_strings(zip_file)
        workbook = ET.fromstring(zip_file.read("xl/workbook.xml"))
        rel_root = ET.fromstring(zip_file.read("xl/_rels/workbook.xml.rels"))
        rels = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rel_root}

        target = None
        for sheet in workbook.findall(".//main:sheet", XLSX_NS):
            if sheet.attrib.get("name") == sheet_name:
                rel_id = sheet.attrib[f"{{{XLSX_NS['rel']}}}id"]
                target = rels[rel_id].lstrip("/")
                if not target.startswith("xl/"):
                    target = f"xl/{target}"
                break
        if target is None:
            raise ValueError(f"Sheet not found: {sheet_name}")

        sheet_root = ET.fromstring(zip_file.read(target))
        rows: List[List[str]] = []
        for row in sheet_root.findall(".//main:sheetData/main:row", XLSX_NS):
            values: Dict[int, str] = {}
            for cell in row.findall("main:c", XLSX_NS):
                col = _column_index(cell.attrib.get("r", ""))
                if col:
                    values[col] = _cell_text(cell, shared_strings)
            if values:
                rows.append([values.get(idx, "") for idx in range(1, max(values) + 1)])
        return rows


def _parse_float(value: object) -> Optional[float]:
    text = str(value or "").strip().replace("：", ":").replace("秒", "").replace("s", "")
    if not text:
        return None
    if ":" in text:
        parts = [float(part) for part in text.split(":")]
        if len(parts) == 2:
            return parts[0] * 60.0 + parts[1]
        if len(parts) == 3:
            return parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
    return float(text)


def _parse_optional_int(value: object) -> Optional[int]:
    text = str(value or "").strip()
    if not text:
        return None
    return int(float(text))


def read_annotations(path: Path, sheet_name: str = "事件级标注表") -> Tuple[List[EvalEvent], List[str]]:
    rows = read_xlsx_sheet_rows(path, sheet_name)
    if not rows:
        raise ValueError(f"No rows found in annotation sheet: {sheet_name}")

    headers = [header.strip() for header in rows[0]]
    required = {"video_name", "gt_event_id", "start_time_s", "end_time_s"}
    missing = sorted(required - set(headers))
    if missing:
        raise ValueError(f"Missing annotation columns: {', '.join(missing)}")

    index = {header: idx for idx, header in enumerate(headers)}
    events: List[EvalEvent] = []
    warnings: List[str] = []
    counters: Dict[str, int] = {}
    last_video_name = ""

    for row_number, row in enumerate(rows[1:], start=2):
        padded = row + [""] * (len(headers) - len(row))
        if not any(str(cell).strip() for cell in padded):
            continue

        video_name = normalize_video_name(padded[index["video_name"]])
        if not video_name:
            video_name = last_video_name
        if not video_name:
            warnings.append(f"row {row_number}: missing video_name")
            continue
        last_video_name = video_name

        counters[video_name] = counters.get(video_name, 0) + 1
        event_id = str(padded[index.get("gt_event_id", -1)] or counters[video_name]).strip()
        start_time = _parse_float(padded[index["start_time_s"]])
        end_time = _parse_float(padded[index["end_time_s"]])
        if start_time is None or end_time is None:
            warnings.append(f"row {row_number}: missing start/end time for {video_name}")
            continue
        sample_level = str(padded[index.get("sample_level", -1)] or "").strip() or infer_sample_level(video_name)
        difficulty_type = str(padded[index.get("difficulty_type", -1)] or "").strip() or infer_difficulty_type(video_name)

        events.append(
            EvalEvent(
                video_name=video_name,
                event_id=event_id,
                start_time_s=start_time,
                end_time_s=end_time,
                start_frame=_parse_optional_int(padded[index.get("start_frame", -1)]),
                end_frame=_parse_optional_int(padded[index.get("end_frame", -1)]),
                sample_level=sample_level,
                difficulty_type=difficulty_type,
                vehicle_note=str(padded[index.get("vehicle_note", -1)] or "").strip(),
                annotation_note=str(padded[index.get("annotation_note", -1)] or "").strip(),
                source_row=row_number,
            )
        )
    return events, warnings


def read_prediction_events(outputs_root: Path, video_name: str) -> Tuple[List[EvalEvent], Optional[Path]]:
    csv_path = outputs_root / video_name / f"{video_name}.csv"
    if not csv_path.exists():
        return [], None

    events: List[EvalEvent] = []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, row in enumerate(reader, start=1):
            start_time = _parse_float(row.get("start_time_s"))
            end_time = _parse_float(row.get("end_time_s"))
            if start_time is None or end_time is None:
                continue
            event_id = str(row.get("event_id") or idx)
            track_id = str(row.get("track_id") or "")
            events.append(
                EvalEvent(
                    video_name=video_name,
                    event_id=event_id,
                    start_time_s=start_time,
                    end_time_s=end_time,
                    start_frame=_parse_optional_int(row.get("start_frame")),
                    end_frame=_parse_optional_int(row.get("end_frame")),
                    sample_level=infer_sample_level(video_name),
                    difficulty_type=infer_difficulty_type(video_name),
                    track_id=track_id,
                    extra={key: str(value) for key, value in row.items() if value is not None},
                )
            )
    return events, csv_path


def _safe_divide(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _metrics_from_counts(tp: int, fp: int, fn: int) -> Dict[str, float]:
    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _format_float(value: float) -> str:
    return f"{value:.4f}"


def _event_row(event: EvalEvent) -> Dict[str, object]:
    return {
        "video_name": event.video_name,
        "event_id": event.event_id,
        "track_id": event.track_id,
        "start_time_s": _format_float(event.start_time_s),
        "end_time_s": _format_float(event.end_time_s),
        "start_frame": event.start_frame if event.start_frame is not None else "",
        "end_frame": event.end_frame if event.end_frame is not None else "",
        "sample_level": event.sample_level,
        "difficulty_type": event.difficulty_type,
        "vehicle_note": event.vehicle_note,
        "annotation_note": event.annotation_note,
    }


def _write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _collect_groups(video_summaries: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[Tuple[str, str], Dict[str, int]] = {}

    def add(group_type: str, group_name: str, row: Dict[str, object]) -> None:
        key = (group_type, group_name)
        groups.setdefault(
            key,
            {
                "videos": 0,
                "gt_count": 0,
                "pred_count": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "strict_tp": 0,
                "strict_fp": 0,
                "strict_fn": 0,
            },
        )
        bucket = groups[key]
        bucket["videos"] += 1
        for field in ("gt_count", "pred_count", "tp", "fp", "fn", "strict_tp", "strict_fp", "strict_fn"):
            bucket[field] += int(row[field])

    for row in video_summaries:
        add("all", "all", row)
        add("sample_level", str(row["sample_level"] or "unknown"), row)
        add("difficulty_type", str(row["difficulty_type"] or "unknown"), row)

    result: List[Dict[str, object]] = []
    for (group_type, group_name), values in sorted(groups.items()):
        metrics = _metrics_from_counts(values["tp"], values["fp"], values["fn"])
        strict_metrics = _metrics_from_counts(values["strict_tp"], values["strict_fp"], values["strict_fn"])
        result.append(
            {
                "group_type": group_type,
                "group_name": group_name,
                **values,
                "precision": _format_float(metrics["precision"]),
                "recall": _format_float(metrics["recall"]),
                "f1": _format_float(metrics["f1"]),
                "strict_precision": _format_float(strict_metrics["precision"]),
                "strict_recall": _format_float(strict_metrics["recall"]),
                "strict_f1": _format_float(strict_metrics["f1"]),
                "event_count_error": values["pred_count"] - values["gt_count"],
            }
        )
    return result


def _expected_event_count_from_name(video_name: str) -> Optional[int]:
    if len(video_name) == 7 and video_name.isdigit():
        return int(video_name[4:6])
    return None


def _classify_unmatched_pred(
    pred: EvalEvent,
    matches: Sequence[EventMatch],
    gt_events: Sequence[EvalEvent],
    threshold: float,
    *,
    dense_mode: bool = False,
    gt_coverage_threshold: float = 0.3,
) -> str:
    matched_gt = {match.gt.event_id for match in matches}
    for gt_event in gt_events:
        metrics = _event_overlap_metrics(gt_event, pred)
        rule = _candidate_match_rule(
            metrics,
            iou_threshold=threshold,
            dense_mode=dense_mode,
            gt_coverage_threshold=gt_coverage_threshold,
        )
        if rule and gt_event.event_id in matched_gt:
            return "duplicate_or_split_candidate"
    return "false_positive"


def evaluate(
    annotations_path: Path,
    outputs_root: Path,
    report_dir: Path,
    *,
    iou_threshold: float,
    dense_gap_seconds: float = 1.0,
    dense_min_pairs: int = 2,
    dense_min_events: int = 4,
    gt_coverage_threshold: float = 0.3,
    model_weights: str,
    include_unannotated_predictions: bool = False,
) -> Dict[str, Path]:
    gt_events, annotation_warnings = read_annotations(annotations_path)
    gt_by_video: Dict[str, List[EvalEvent]] = {}
    for event in gt_events:
        gt_by_video.setdefault(event.video_name, []).append(event)

    output_videos = {
        normalize_video_name(path.name)
        for path in outputs_root.iterdir()
        if path.is_dir() and normalize_video_name(path.name)
    } if outputs_root.exists() else set()
    video_names = select_evaluation_video_names(
        annotation_video_names=gt_by_video.keys(),
        output_video_names=output_videos,
        include_unannotated_predictions=include_unannotated_predictions,
    )
    ignored_output_videos = sorted(output_videos - set(video_names))

    match_rows: List[Dict[str, object]] = []
    unmatched_gt_rows: List[Dict[str, object]] = []
    unmatched_pred_rows: List[Dict[str, object]] = []
    video_summary_rows: List[Dict[str, object]] = []
    annotation_check_rows: List[Dict[str, object]] = []

    for video_name in video_names:
        gt_for_video = gt_by_video.get(video_name, [])
        pred_for_video, pred_csv = read_prediction_events(outputs_root, video_name)
        result = match_events(
            gt_for_video,
            pred_for_video,
            iou_threshold=iou_threshold,
            dense_gap_seconds=dense_gap_seconds,
            dense_min_pairs=dense_min_pairs,
            dense_min_events=dense_min_events,
            gt_coverage_threshold=gt_coverage_threshold,
        )
        strict_result = match_events(gt_for_video, pred_for_video, iou_threshold=iou_threshold, dense_mode=False)
        summary = summarize_matches(result)
        strict_summary = summarize_matches(strict_result)
        sample_level = (gt_for_video[0].sample_level if gt_for_video else infer_sample_level(video_name))
        difficulty_type = (gt_for_video[0].difficulty_type if gt_for_video else infer_difficulty_type(video_name))

        for match in result.matches:
            match_rows.append(
                {
                    "video_name": video_name,
                    "gt_event_id": match.gt.event_id,
                    "pred_event_id": match.pred.event_id,
                    "track_id": match.pred.track_id,
                    "match_rule": match.match_rule,
                    "temporal_iou": _format_float(match.iou),
                    "gt_coverage": _format_float(match.gt_coverage),
                    "pred_coverage": _format_float(match.pred_coverage),
                    "start_error_s": _format_float(match.start_error_s),
                    "end_error_s": _format_float(match.end_error_s),
                    "gt_start_time_s": _format_float(match.gt.start_time_s),
                    "gt_end_time_s": _format_float(match.gt.end_time_s),
                    "pred_start_time_s": _format_float(match.pred.start_time_s),
                    "pred_end_time_s": _format_float(match.pred.end_time_s),
                    "matching_mode": result.matching_mode,
                    "sample_level": sample_level,
                    "difficulty_type": difficulty_type,
                    "vehicle_note": match.gt.vehicle_note,
                }
            )
        for event in result.unmatched_gt:
            row = _event_row(event)
            row["error_type"] = "FN"
            unmatched_gt_rows.append(row)
        for event in result.unmatched_pred:
            row = _event_row(event)
            row["error_type"] = "FP"
            row["fp_reason"] = _classify_unmatched_pred(
                event,
                result.matches,
                gt_for_video,
                iou_threshold,
                dense_mode=result.matching_mode == "dense_relaxed",
                gt_coverage_threshold=gt_coverage_threshold,
            )
            unmatched_pred_rows.append(row)

        video_summary_rows.append(
            {
                "video_name": video_name,
                "sample_level": sample_level,
                "difficulty_type": difficulty_type,
                "matching_mode": result.matching_mode,
                "dense_adjacent_pairs": result.dense_adjacent_pairs,
                "gt_count": int(summary["gt_count"]),
                "pred_count": int(summary["pred_count"]),
                "tp": int(summary["tp"]),
                "fp": int(summary["fp"]),
                "fn": int(summary["fn"]),
                "precision": _format_float(float(summary["precision"])),
                "recall": _format_float(float(summary["recall"])),
                "f1": _format_float(float(summary["f1"])),
                "strict_tp": int(strict_summary["tp"]),
                "strict_fp": int(strict_summary["fp"]),
                "strict_fn": int(strict_summary["fn"]),
                "strict_precision": _format_float(float(strict_summary["precision"])),
                "strict_recall": _format_float(float(strict_summary["recall"])),
                "strict_f1": _format_float(float(strict_summary["f1"])),
                "event_count_error": int(summary["event_count_error"]),
                "prediction_csv": str(pred_csv) if pred_csv else "",
            }
        )

        expected = _expected_event_count_from_name(video_name)
        annotated = len(gt_for_video)
        annotation_check_rows.append(
            {
                "video_name": video_name,
                "filename_expected_events": expected if expected is not None else "",
                "annotated_events": annotated,
                "status": "OK" if expected == annotated else "数量不一致",
            }
        )

    group_summary_rows = _collect_groups(video_summary_rows)
    warning_rows = [{"warning": warning} for warning in annotation_warnings]

    report_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "match_detail": report_dir / "event_match_detail.csv",
        "video_summary": report_dir / "video_summary.csv",
        "group_summary": report_dir / "group_summary.csv",
        "unmatched_gt": report_dir / "unmatched_gt.csv",
        "unmatched_pred": report_dir / "unmatched_pred.csv",
        "annotation_check": report_dir / "annotation_check.csv",
        "annotation_warnings": report_dir / "annotation_warnings.csv",
        "report": report_dir / "event_eval_report.md",
    }

    _write_csv(
        outputs["match_detail"],
        match_rows,
        [
            "video_name",
            "gt_event_id",
            "pred_event_id",
            "track_id",
            "match_rule",
            "temporal_iou",
            "gt_coverage",
            "pred_coverage",
            "start_error_s",
            "end_error_s",
            "gt_start_time_s",
            "gt_end_time_s",
            "pred_start_time_s",
            "pred_end_time_s",
            "matching_mode",
            "sample_level",
            "difficulty_type",
            "vehicle_note",
        ],
    )
    event_fields = [
        "video_name",
        "event_id",
        "track_id",
        "start_time_s",
        "end_time_s",
        "start_frame",
        "end_frame",
        "sample_level",
        "difficulty_type",
        "vehicle_note",
        "annotation_note",
        "error_type",
    ]
    _write_csv(outputs["unmatched_gt"], unmatched_gt_rows, event_fields)
    _write_csv(outputs["unmatched_pred"], unmatched_pred_rows, event_fields + ["fp_reason"])
    _write_csv(
        outputs["video_summary"],
        video_summary_rows,
        [
            "video_name",
            "sample_level",
            "difficulty_type",
            "matching_mode",
            "dense_adjacent_pairs",
            "gt_count",
            "pred_count",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "strict_tp",
            "strict_fp",
            "strict_fn",
            "strict_precision",
            "strict_recall",
            "strict_f1",
            "event_count_error",
            "prediction_csv",
        ],
    )
    _write_csv(
        outputs["group_summary"],
        group_summary_rows,
        [
            "group_type",
            "group_name",
            "videos",
            "gt_count",
            "pred_count",
            "tp",
            "fp",
            "fn",
            "precision",
            "recall",
            "f1",
            "strict_tp",
            "strict_fp",
            "strict_fn",
            "strict_precision",
            "strict_recall",
            "strict_f1",
            "event_count_error",
        ],
    )
    _write_csv(
        outputs["annotation_check"],
        annotation_check_rows,
        ["video_name", "filename_expected_events", "annotated_events", "status"],
    )
    _write_csv(outputs["annotation_warnings"], warning_rows, ["warning"])

    all_group = next(row for row in group_summary_rows if row["group_type"] == "all")
    dense_rows = [row for row in video_summary_rows if row["matching_mode"] == "dense_relaxed"]
    lines = [
        "# 事件级评估报告",
        "",
        f"- 人工标注表：`{annotations_path}`",
        f"- 系统输出目录：`{outputs_root}`",
        f"- 记录的模型权重：`{model_weights}`",
        f"- 严格匹配阈值：Temporal IoU >= `{iou_threshold}`",
        (
            f"- 密集场景判定：人工事件数 >= `{dense_min_events}`，且相邻人工事件间隔 <= "
            f"`{dense_gap_seconds}` 秒的成对数 >= `{dense_min_pairs}`。"
        ),
        (
            f"- 密集场景宽松命中：Temporal IoU >= `{iou_threshold}` 或人工事件覆盖率 >= "
            f"`{gt_coverage_threshold}`。"
        ),
        "- 说明：本脚本只评估已有输出，不运行模型；如果要评估 v3，请先用 `weights/lane_seg_v3.pt` 生成 `data/outputs`。",
        "",
        "## 总体结果（自适应口径）",
        "",
        "| 口径 | GT事件 | 预测事件 | TP | FP | FN | Precision | Recall | F1 | 数量差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| 自适应匹配 | {all_group['gt_count']} | {all_group['pred_count']} | {all_group['tp']} | "
            f"{all_group['fp']} | {all_group['fn']} | {all_group['precision']} | "
            f"{all_group['recall']} | {all_group['f1']} | {all_group['event_count_error']} |"
        ),
        (
            f"| 严格 IoU 对照 | {all_group['gt_count']} | {all_group['pred_count']} | "
            f"{all_group['strict_tp']} | {all_group['strict_fp']} | {all_group['strict_fn']} | "
            f"{all_group['strict_precision']} | {all_group['strict_recall']} | "
            f"{all_group['strict_f1']} | {all_group['event_count_error']} |"
        ),
        "",
        "## 分组结果",
        "",
        "| 分组类型 | 分组 | 视频数 | GT事件 | 预测事件 | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in group_summary_rows:
        lines.append(
            f"| {row['group_type']} | {row['group_name']} | {row['videos']} | {row['gt_count']} | "
            f"{row['pred_count']} | {row['tp']} | {row['fp']} | {row['fn']} | "
            f"{row['precision']} | {row['recall']} | {row['f1']} |"
        )
    if dense_rows:
        lines.extend(["", "## 启用密集宽松匹配的视频", ""])
        lines.append("| 视频 | 样本类型 | 困难类型 | 相邻密集对数 | 自适应TP/FP/FN | 严格TP/FP/FN |")
        lines.append("|---|---|---|---:|---|---|")
        for row in dense_rows:
            lines.append(
                f"| {row['video_name']} | {row['sample_level']} | {row['difficulty_type']} | "
                f"{row['dense_adjacent_pairs']} | {row['tp']}/{row['fp']}/{row['fn']} | "
                f"{row['strict_tp']}/{row['strict_fp']}/{row['strict_fn']} |"
            )
    mismatches = [row for row in annotation_check_rows if row["status"] != "OK"]
    if mismatches:
        lines.extend(["", "## 标注数量核对", ""])
        for row in mismatches:
            lines.append(
                f"- `{row['video_name']}`：文件名标称 {row['filename_expected_events']}，"
                f"标注表 {row['annotated_events']}。"
            )
    if annotation_warnings:
        lines.extend(["", "## 标注读取警告", ""])
        lines.extend(f"- {warning}" for warning in annotation_warnings)
    if ignored_output_videos:
        lines.extend(["", "## 未纳入评估的输出目录", ""])
        lines.append("- 默认只评估人工标注表中的视频，以下输出目录被忽略：")
        lines.extend(f"- `{video_name}`" for video_name in ignored_output_videos)

    outputs["report"].write_text("\n".join(lines) + "\n", encoding="utf-8")
    return outputs


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate event-level occupancy detection results.")
    parser.add_argument("--annotations", default=str(DEFAULT_ANNOTATIONS), help="Path to event annotation xlsx.")
    parser.add_argument("--outputs", default=str(DEFAULT_OUTPUTS), help="Root directory containing per-video outputs.")
    parser.add_argument("--out", default=str(DEFAULT_REPORT_DIR), help="Directory for evaluation reports.")
    parser.add_argument("--iou-threshold", type=float, default=0.3, help="Temporal IoU threshold for matching.")
    parser.add_argument("--dense-gap-seconds", type=float, default=1.0, help="Max adjacent GT gap for dense videos.")
    parser.add_argument("--dense-min-pairs", type=int, default=2, help="Min dense adjacent GT pairs for relaxed matching.")
    parser.add_argument("--dense-min-events", type=int, default=4, help="Min GT events before dense matching is allowed.")
    parser.add_argument(
        "--gt-coverage-threshold",
        type=float,
        default=0.3,
        help="GT coverage threshold used for relaxed matching in dense videos.",
    )
    parser.add_argument(
        "--model-weights",
        default=str(DEFAULT_MODEL_WEIGHTS),
        help="Model weights label recorded in the report; evaluator does not run inference.",
    )
    parser.add_argument(
        "--include-unannotated-predictions",
        action="store_true",
        help="Also count output folders that do not exist in the annotation table.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    outputs = evaluate(
        Path(args.annotations),
        Path(args.outputs),
        Path(args.out),
        iou_threshold=args.iou_threshold,
        dense_gap_seconds=args.dense_gap_seconds,
        dense_min_pairs=args.dense_min_pairs,
        dense_min_events=args.dense_min_events,
        gt_coverage_threshold=args.gt_coverage_threshold,
        model_weights=args.model_weights,
        include_unannotated_predictions=args.include_unannotated_predictions,
    )
    print("Event-level evaluation completed.")
    for label, path in outputs.items():
        print(f"{label}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
