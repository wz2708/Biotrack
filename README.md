# Samurai Fish Tracking Pipeline

End-to-end pipeline for fish detection, tracking, ReID, and keypoint-grounded evaluation.  
Two main lines: **SAM2** (baseline tracking, also provides high-quality boxes) and **YOLO** (detection finetune + tracking with simple fixed tracker). ReID improves ID stability, and a metrics module evaluates all results against keypoints.

## Repository Map
- `yolo_finetune/` — data prep, occlusion synthesis, YOLO training/eval.
- `yolo_tracking/` — simple fixed trackers + batch/single inference, SAM2-format CSV/video output.
- `sam2_scripts/` — SAM2 tracking baseline (segment-wise).
- `reID_finetune/` — data extraction from SAM2 results, ReID training/evaluation.
- `metrics_evaluation/` — keypoint-grounded metrics (single segment and batch merge).
- `results/` — model inference outputs per segment.
- `4_fish_data/` — videos + keypoints (`segment_xxxx/segment_xxxx.mp4` + `keypoints_segment_xxxx.csv`).

## Quick Start (minimal path to end-to-end)
1) **Run tracking (choose one or both)**
   - SAM2: `python sam2_scripts/sam2_pure.py --video_path 4_fish_data/segment_0001/segment_0001.mp4 --txt_path 4_fish_data/segment_0001/bbx.txt --output_csv results/segment_0001/sam2_pure_segment_0001.csv`
   - YOLO tracking: `python yolo_tracking/run_tracking.py --video 4_fish_data/segment_0001/segment_0001.mp4 --tracker simple_basic --csv-path results/segment_0001/basic_yolo_tracking_segment_0001.csv`
2) **(Optional) YOLO finetune for better detection**
   - Generate data: `python yolo_finetune/scripts/generate_from_segments.py` and `generate_occlusion.py`
   - Train: `python yolo_finetune/scripts/train.py --config yolo_finetune/config.yaml`
   - Use the new weights in `yolo_tracking/run_tracking.py` via `--weights`
3) **(Optional) ReID finetune to stabilize IDs**
   - Extract data from SAM2 results: `python reID_finetune/scripts/extract_data.py`
   - Train: `python reID_finetune/scripts/train.py`
   - Evaluate: `python reID_finetune/scripts/evaluate.py`
4) **Evaluate (keypoint-grounded)**
   - Single segment: `python metrics_evaluation/evaluate.py --merged-tracking results/segment_0001/basic_yolo_tracking_segment_0001.csv --keypoints-root 4_fish_data/segment_0001/keypoints_segment_0001.csv`
   - Batch all segments: `python metrics_evaluation/batch_eval_segments.py --results-root results --filename-pattern "basic_yolo_tracking_segment_*.csv" --keypoints-root 4_fish_data --output-dir metrics_evaluation/results_batch`
   - Outputs: frame-object CSV + summary JSON with TA/TP/TR/KCR and per-object/per-segment stats.

## Components
### SAM2 Line
- Script: `sam2_scripts/sam2_pure.py`
- Does segment-wise tracking, outputs `results/segment_xxxx/sam2_pure_segment_xxxx.csv` + optional video.
- Provides higher-quality boxes that can seed YOLO finetune and ReID data extraction.

### YOLO Detection Finetune
- Data prep: `yolo_finetune/scripts/generate_from_segments.py` (original), `generate_occlusion.py` (synthetic occlusion, direct train/val split).
- Train: `yolo_finetune/scripts/train.py` (uses `config.yaml`; local `yolo11n.pt` for AMP check; rect/shuffle fix; duplicate-label log filter).
- Evaluate: `yolo_finetune/scripts/evaluate.py`.
- Paths are relative to `yolo_finetune/`; outputs under `yolo_finetune/runs/train/...`.

### YOLO Tracking
- Trackers: simple fixed variants (basic/original/advanced); main entry `yolo_tracking/run_tracking.py`.
- Supports single video or batch; outputs SAM2-style CSV (`frame_id,seg_id,obj_id,x,y,w,h,mask_area`) and optional video.
- Mask area computed with the same foreground-threshold method as occlusion generation.
- ReID optional (trainable or HSV) as a switch.

### ReID Finetune
- Data extraction from SAM2 results + videos: `reID_finetune/scripts/extract_data.py` (Otsu + morphology; reduced min mask area).
- Training: `reID_finetune/scripts/train.py` (Triplet + hard negatives; ResNet backbones).
- Evaluation: `reID_finetune/scripts/evaluate.py` (multi-model comparison; baseline ImageNet allowed).
- Config in `reID_finetune/config.yaml`.

### Metrics & Evaluation (Keypoint-Grounded)
- Single segment: `metrics_evaluation/evaluate.py`
  - Uses keypoints as GT (IDs 1–4 fixed), remaps tracking IDs to GT via nearest-center per-frame.
  - Computes:
    - TA / TR: fraction of object-frames with keypoint coverage ≥ threshold (default 0.8).
    - TP: correct among frames that have a tracking box.
    - KCR: covered keypoints / total keypoints.
  - Only frames with keypoints are evaluated; coverage by keypoint type and confidence recorded.
- Batch merge: `metrics_evaluation/batch_eval_segments.py`
  - Iterates all `results/segment_*`, pairs with `4_fish_data/segment_*/keypoints_segment_*.csv`, evaluates per-segment, then merges frame IDs with offsets into a global CSV/JSON (per-segment metrics included).

## Data & Outputs
- Input keypoints: `4_fish_data/segment_xxxx/keypoints_segment_xxxx.csv` (GT, IDs 1–4).
- Tracking outputs: `results/segment_xxxx/*.csv` (SAM2 or YOLO tracking).
- Evaluation outputs: under `metrics_evaluation/results*` (frame-object CSV + summary JSON); merged results include per-segment breakdown.

## Requirements (core)
Install via pip (adjust torch/cu versions to your GPU):
```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu121
pip install ultralytics opencv-python numpy pandas scipy matplotlib tqdm pyyaml
```
SAM2 may require its own setup as documented in `sam2` upstream (model weights, env).

## Notes & Tips
- ID consistency: tracking IDs are remapped to GT keypoint IDs during evaluation, so differing tracker IDs do not affect metrics.
- Coverage threshold controls strictness (default 0.8). Higher = stricter.
- For segments with missing keypoints, only frames with keypoints are counted (denominator = keypoint frames).
- If merge still spawns new IDs, batch evaluation is robust because it remaps per-frame to GT IDs; for upstream merging, relax `max_distance/area_tolerance` in `metrics_evaluation/utils/id_matcher.py`.

## Typical Pipelines
- **SAM2-only baseline**: run `sam2_pure.py` → eval with `evaluate.py`.
- **YOLO finetune + tracking**: generate data → train YOLO → run `yolo_tracking/run_tracking.py` with new weights → eval.
- **ReID enhancement**: extract from SAM2 → train ReID → enable ReID switch in tracking → eval.
- **Global comparison**: run `batch_eval_segments.py` on different tracking CSV patterns (e.g., SAM2 vs YOLO) and compare merged summaries.

