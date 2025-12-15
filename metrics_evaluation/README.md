# Metrics Evaluation

Evaluation scripts for tracking results against keypoints ground truth.

## Overview

This module provides:
1. **ID Matching & Merging**: Merge tracking results from multiple segments with consistent global IDs
2. **Evaluation**: Compute tracking accuracy, keypoint coverage, and other metrics
3. **Visualization**: Generate plots and charts for analysis

## Workflow

### Step 1: Merge Segments

Merge tracking results from multiple segments into a single CSV with consistent global IDs:

```bash
# Merge basic YOLO tracking results
python metrics_evaluation/merge_segments.py \
    --results-root results \
    --filename-pattern "basic_yolo_tracking_segment_*.csv" \
    --output metrics_evaluation/merged/basic_yolo_tracking_merged.csv

# Merge SAM2 results
python metrics_evaluation/merge_segments.py \
    --results-root results \
    --filename-pattern "sam2_pure_segment_*.csv" \
    --output metrics_evaluation/merged/sam2_pure_merged.csv
```

**Parameters**:
- `--max-distance`: Maximum distance for ID matching (default: 200.0 pixels)
- `--area-tolerance`: Area tolerance for matching (default: 0.5, means 50% difference allowed)
- `--min-match-score`: Minimum match score to consider valid (default: 0.3)

### Step 2: Evaluate

Evaluate merged tracking results against keypoints:

```bash
python metrics_evaluation/evaluate.py \
    --merged-tracking metrics_evaluation/merged/basic_yolo_tracking_merged.csv \
    --keypoints-root 4_fish_data \
    --output-dir metrics_evaluation/results/basic_yolo_tracking \
    --coverage-threshold 0.5
```

**Output**:
- `evaluation_frame_object.csv`: Detailed frame-object level results
- `evaluation_summary.json`: Aggregate metrics

### Step 3: Visualize

Generate visualizations:

```bash
# Single method
python metrics_evaluation/visualize.py \
    --results-dir metrics_evaluation/results/basic_yolo_tracking

# Compare multiple methods
python metrics_evaluation/visualize.py \
    --compare \
        metrics_evaluation/results/basic_yolo_tracking \
        metrics_evaluation/results/sam2_pure \
        metrics_evaluation/results/sam2_yolo_restart \
    --output-dir metrics_evaluation/visualizations/comparison
```

## Evaluation Metrics

### Tracking Correctness

- **Tracking Accuracy (TA)**: Percentage of object-frames correctly tracked (>50% keypoints covered)
- **Tracking Precision (TP)**: Percentage of tracked bboxes that are correct
- **Tracking Recall (TR)**: Percentage of ground truth objects that are tracked

### Coverage Metrics

- **Keypoint Coverage Rate (KCR)**: Percentage of keypoints covered by bboxes (only for correctly tracked objects)
- **Per-Keypoint Coverage**: Coverage for each keypoint type (chin, mouth, head, middle, tail)
- **Confidence-based Coverage**: Coverage for high/medium/low confidence keypoints

### Per-Object Metrics

- **Per-Object TA**: Tracking accuracy for each object (1-4)
- **Per-Object KCR**: Keypoint coverage rate for each object

## Data Structure

### Merged Tracking CSV

```csv
global_frame_id,global_obj_id,x,y,w,h,mask_area,method
0,1,36,43,51,200,0,basic_yolo_tracking
0,2,289,631,255,96,0,basic_yolo_tracking
...
```

### Evaluation Frame-Object CSV

```csv
global_frame_id,gt_obj_id,tracking_obj_id,
kp_total_count,kp_covered_count,kp_covered_ratio,
chin_covered,mouth_covered,head_covered,middle_covered,tail_covered,
is_tracking_correct,
bbox_x,bbox_y,bbox_w,bbox_h,
kp_high_conf_count,kp_high_conf_covered,kp_high_conf_ratio,
kp_medium_conf_count,kp_medium_conf_covered,kp_medium_conf_ratio,
kp_low_conf_count,kp_low_conf_covered,kp_low_conf_ratio
```

## ID Matching Strategy

The ID matching uses:
1. **Position**: Bbox center distance (60% weight)
2. **Size**: Mask area similarity (40% weight)

Matching is performed between:
- Previous segment's last frame bboxes
- Next segment's first frame bboxes

Using Hungarian algorithm for optimal matching.

## Files

- `merge_segments.py`: Merge segments with ID matching
- `evaluate.py`: Evaluate tracking results
- `visualize.py`: Generate visualizations
- `utils/`: Utility functions
  - `data_loader.py`: Load keypoints and tracking data
  - `id_matcher.py`: ID matching logic

