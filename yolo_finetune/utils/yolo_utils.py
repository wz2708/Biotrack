"""
YOLO format utilities for dataset creation and validation.
"""

import os
import os.path as osp
import yaml
from pathlib import Path
from typing import Dict, List, Tuple, Optional


def write_yolo_label(label_path: str, yolo_bboxes: List[str]):
    """
    Write YOLO format labels to file.
    
    Args:
        label_path: Path to label file
        yolo_bboxes: List of YOLO format strings: "class_id cx cy nw nh"
    """
    os.makedirs(osp.dirname(label_path), exist_ok=True)
    
    with open(label_path, 'w') as f:
        for bbox in yolo_bboxes:
            f.write(bbox + '\n')


def create_dataset_yaml(
    output_dir: str,
    train_dir: str = "images/train",
    val_dir: str = "images/val",
    class_names: Dict[int, str] = None
) -> str:
    """
    Create YOLO dataset.yaml file.
    
    Args:
        output_dir: Dataset root directory
        train_dir: Training images directory (relative to output_dir)
        val_dir: Validation images directory (relative to output_dir)
        class_names: Dictionary mapping class_id to class name
    
    Returns:
        Path to created dataset.yaml file
    """
    if class_names is None:
        class_names = {0: "fish"}
    
    # Ensure absolute path - use abspath to get correct absolute path
    # This handles both relative and absolute input paths correctly
    abs_output_dir = osp.abspath(osp.expanduser(output_dir))
    
    data = {
        "path": abs_output_dir,  # Use absolute path to avoid path resolution issues
        "train": train_dir,
        "val": val_dir,
        "names": class_names
    }
    
    yaml_path = osp.join(output_dir, "dataset.yaml")
    os.makedirs(output_dir, exist_ok=True)
    
    with open(yaml_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)
    
    return yaml_path


def validate_yolo_dataset(dataset_dir: str) -> Tuple[bool, List[str]]:
    """
    Validate YOLO dataset structure.
    
    Args:
        dataset_dir: Dataset root directory
    
    Returns:
        Tuple of (is_valid, list_of_errors)
    """
    errors = []
    dataset_path = Path(dataset_dir)
    
    # Check dataset.yaml
    yaml_path = dataset_path / "dataset.yaml"
    if not yaml_path.exists():
        errors.append(f"dataset.yaml not found: {yaml_path}")
        return False, errors
    
    # Load dataset.yaml
    try:
        with open(yaml_path, 'r') as f:
            dataset_config = yaml.safe_load(f)
    except Exception as e:
        errors.append(f"Failed to load dataset.yaml: {e}")
        return False, errors
    
    # Check train/val directories
    train_dir = dataset_path / dataset_config.get("train", "images/train")
    val_dir = dataset_path / dataset_config.get("val", "images/val")
    
    if not train_dir.exists():
        errors.append(f"Train directory not found: {train_dir}")
    if not val_dir.exists():
        errors.append(f"Val directory not found: {val_dir}")
    
    # Check for images and labels
    if train_dir.exists():
        train_images = list(train_dir.glob("*.jpg")) + list(train_dir.glob("*.png"))
        train_labels = list((train_dir.parent.parent / "labels" / "train").glob("*.txt"))
        
        if len(train_images) == 0:
            errors.append(f"No training images found in {train_dir}")
        if len(train_labels) == 0:
            errors.append(f"No training labels found")
        if len(train_images) != len(train_labels):
            errors.append(f"Mismatch: {len(train_images)} images but {len(train_labels)} labels")
    
    if val_dir.exists():
        val_images = list(val_dir.glob("*.jpg")) + list(val_dir.glob("*.png"))
        val_labels = list((val_dir.parent.parent / "labels" / "val").glob("*.txt"))
        
        if len(val_images) == 0:
            errors.append(f"No validation images found in {val_dir}")
        if len(val_labels) == 0:
            errors.append(f"No validation labels found")
        if len(val_images) != len(val_labels):
            errors.append(f"Mismatch: {len(val_images)} images but {len(val_labels)} labels")
    
    return len(errors) == 0, errors


def get_dataset_stats(dataset_dir: str) -> Dict:
    """
    Get statistics about YOLO dataset.
    
    Args:
        dataset_dir: Dataset root directory
    
    Returns:
        Dictionary with dataset statistics
    """
    stats = {
        "train": {"images": 0, "labels": 0, "bboxes": 0},
        "val": {"images": 0, "labels": 0, "bboxes": 0}
    }
    
    dataset_path = Path(dataset_dir)
    
    # Load dataset.yaml
    yaml_path = dataset_path / "dataset.yaml"
    if not yaml_path.exists():
        return stats
    
    try:
        with open(yaml_path, 'r') as f:
            dataset_config = yaml.safe_load(f)
    except Exception:
        return stats
    
    # Count train/val images and labels
    train_dir = dataset_path / dataset_config.get("train", "images/train")
    val_dir = dataset_path / dataset_config.get("val", "images/val")
    train_label_dir = dataset_path / "labels" / "train"
    val_label_dir = dataset_path / "labels" / "val"
    
    for split, img_dir, lbl_dir in [("train", train_dir, train_label_dir), ("val", val_dir, val_label_dir)]:
        if img_dir.exists():
            images = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
            stats[split]["images"] = len(images)
        
        if lbl_dir.exists():
            labels = list(lbl_dir.glob("*.txt"))
            stats[split]["labels"] = len(labels)
            
            # Count bboxes
            bbox_count = 0
            for lbl_file in labels:
                try:
                    with open(lbl_file, 'r') as f:
                        bbox_count += len([line for line in f if line.strip()])
                except Exception:
                    pass
            stats[split]["bboxes"] = bbox_count
    
    return stats

