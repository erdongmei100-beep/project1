# Emergency Lane Occupancy Detection

Computer-vision pipeline for emergency-lane occupancy detection, event extraction, and evidence review from roadside videos. The current project is no longer just a basic detector demo: it already includes dynamic emergency-lane segmentation, enhanced multi-object tracking, event-level accumulation, optional license-plate recognition (LPR), and a Streamlit review terminal for manual verification.

## Current Progress

The repository currently contains these completed or partially completed capabilities:

- Vehicle detection and tracking based on YOLO + ByteTrack-style association.
- Enhanced tracker logic for highway-side oblique views, including better re-identification after short occlusion and large lateral motion.
- Duplicate / merged-box filtering to reduce false vehicle boxes caused by perspective overlap or partial detections.
- Dynamic emergency-lane segmentation with ROI validation and short-term fallback to the last valid lane mask.
- Event accumulation that converts frame-wise occupancy into violation events with start/end frames and duration.
- Evidence export for snapshots, annotated videos, CSV metadata, and event clips.
- Optional LPR enrichment and a Streamlit review UI for downstream checking.
- Hard-example mining and lane-segmentation training utilities.
- Unit tests covering geometry, ROI stability, event reconnection, duplicate-box filtering, and enhanced tracking.

Available experiment assets already exist under `runs/segment/`, including training curves, confusion matrices, qualitative validation plots, and checkpoints for multiple lane-segmentation runs.

## Pipeline Overview

The main runner is [`run.py`](./run.py). For each input video, the pipeline does the following:

1. Runs vehicle detection and tracking.
2. Runs a lane-segmentation model to obtain the emergency-lane mask.
3. Validates and stabilizes the lane ROI with `ROIManager`.
4. Uses tracked vehicle footpoints to judge whether a vehicle occupies the emergency lane.
5. Aggregates consecutive occupied frames into event records.
6. Exports snapshots, annotated video, CSV records, and optional event clips.
7. Optionally enriches the event CSV with license-plate recognition results.

## Key Modules

- `src/dettrack/`
  Detection, duplicate-box filtering, and the enhanced tracker wrapper.
- `src/roi/`
  Dynamic ROI extraction and validity management.
- `src/logic/`
  Event accumulation and reconnect logic.
- `src/lpr/`
  LPR recognition and CSV enrichment.
- `src/render/`
  Overlay rendering for videos and evidence frames.
- `tools/`
  Data capture, ROI generation/preview, hard-example mining, and training scripts.
- `app.py`
  Streamlit review terminal for event and plate verification.

## Environment Setup

Python `3.10+` is recommended. For GPU inference/training, install a CUDA-enabled PyTorch build first, then install the project dependencies.

```bash
# Example for CUDA 11.8; change the URL/version to match your environment
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Notes:

- `requirements.txt` contains runtime dependencies only. Tests in this repo use the Python standard library `unittest`, so `pytest` is not required.
- `hyperlpr3` and `onnxruntime-gpu` are needed only if you want to run the LPR stage.
- If your environment cannot access Ultralytics downloads, keep weights locally and point the config to local files.

## Default Runtime Configuration

The default runtime configuration is [`configs/default.yaml`](./configs/default.yaml). The current default flow is:

- Vehicle detector: `yolov8n.pt`
- Lane segmentation model: `weights/lane_seg_v3.pt`
- Tracker preset: `configs/tracker/bytetrack_highway.yaml`
- Dynamic ROI mode enabled
- Event reconnect window enabled
- LPR enabled by configuration

An alternative balancing config is also present in `configs/default_balanced.yaml`.

## Quick Start

Run a single video:

```bash
python run.py --source data/videos/12-12.mp4 --save-video --save-csv --clip
```

Run a directory of videos:

```bash
python run.py --source data/videos --save-video --save-csv
```

Enable diagnostic logging and failure snapshots:

```bash
python run.py --source data/videos/12-12.mp4 --save-video --save-csv --diagnose
```

Force LPR post-processing from CLI:

```bash
python run.py --source data/videos/12-12.mp4 --save-csv --lpr
```

Use a custom config or tracker preset:

```bash
python run.py --source data/videos/12-12.mp4 --config configs/default_balanced.yaml --tracker-config configs/tracker/bytetrack_highway.yaml
```

## Output Layout

Outputs are written per input video under `data/outputs/<source_stem>/`.

Typical generated files include:

- `<source_stem>.mp4`
  Annotated video, when `--save-video` is enabled.
- `<source_stem>.csv`
  Event CSV with frame/time metadata.
- `events_with_plate.csv`
  LPR-enriched event CSV when LPR is enabled.
- `snapshots/`
  Best evidence frame per event.
- `raw_snapshots/`
  Raw source frame for each saved event.
- `clips/`
  Event-level video clips when `--clip` is enabled.
- `failures/`
  ROI failure snapshots when `--diagnose` is enabled.
- `debug_log.csv`
  Frame-level diagnostic log.
- `report_analysis.png`
  Diagnostic summary plot if plotting succeeds.

## Review Terminal

After generating `events_with_plate.csv`, you can launch the manual review UI:

```bash
streamlit run app.py
```

The review terminal is intended for:

- browsing violation events,
- checking evidence frames and plate crops,
- correcting plate text,
- filtering out invalid or irrelevant events.

## Data and Tooling

Useful helper scripts:

- `tools/train.py`
  Train a lane-segmentation model.
- `tools/mine_hard_examples.py`
  Mine difficult lane-segmentation frames from raw videos.
- `tools/random_capture.py`
  Sample frames from videos for annotation.
- `tools/roi_make.py`
  Manual ROI polygon annotation.
- `tools/roi_preview.py`
  ROI preview overlay.
- `tools/roi_auto_line.py`
  Semi-automatic ROI generation from lane-line cues.

## Testing

Run all unit tests with:

```bash
python -m unittest discover -s tests -v
```

The current test suite covers:

- geometry utilities,
- ROI update and fallback behavior,
- event segmentation and reconnect logic,
- duplicate-box filtering,
- enhanced tracker recovery behavior.

## Current Gaps

The project is already usable as an engineering prototype, but there are still clear next steps:

- robustness under extreme conditions such as night scenes, rain, glare, heavy occlusion, and low-quality video,
- formal benchmark construction for difficult scenarios,
- systematic ablation experiments for paper writing,
- polished demo materials for external presentation.

## Troubleshooting

- **CUDA is not used**
  Verify the GPU-enabled PyTorch build is installed and the config device is correct.
- **Lane ROI is unstable**
  Run with `--diagnose` and inspect `failures/`, `debug_log.csv`, and `report_analysis.png`.
- **No event CSV is produced**
  Check whether the tracker is producing IDs and whether the dynamic lane mask is accepted often enough.
- **LPR output is empty**
  Check whether `hyperlpr3` is installed, the plate crop quality is sufficient, and the source snapshot path exists.
- **Test command using `pytest` fails**
  This repo currently uses `unittest`; run `python -m unittest discover -s tests -v` instead.
