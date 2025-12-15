"""
ReID dataset utilities.
"""

import os
import os.path as osp
from pathlib import Path
from typing import Dict, List, Tuple
from collections import defaultdict


def create_reid_dataset(
    data_root: str,
    split: str = "train"
) -> Dict[str, List[str]]:
    """
    Create ReID dataset structure from extracted images.
    
    Args:
        data_root: Root directory containing extracted images
        split: Dataset split ("train" or "val")
    
    Returns:
        Dictionary mapping identity_id to list of image paths
    """
    data_path = Path(data_root) / split
    if not data_path.exists():
        return {}
    
    dataset = defaultdict(list)
    
    # Find all identity directories
    # Identity format: identity_segment_XXXX_Y (e.g., identity_segment_0000_0)
    for identity_dir in data_path.iterdir():
        if identity_dir.is_dir() and identity_dir.name.startswith('identity_'):
            # Use full identity name as key to preserve segment+obj_id uniqueness
            identity_name = identity_dir.name  # e.g., "identity_segment_0000_0"
            
            # Find all images
            for img_file in identity_dir.glob("*.jpg"):
                dataset[identity_name].append(str(img_file))
    
    return dict(dataset)


def get_dataset_stats(data_root: str) -> Dict:
    """
    Get statistics about the ReID dataset.
    
    Args:
        data_root: Root directory containing extracted images
    
    Returns:
        Dictionary with dataset statistics
    """
    stats = {
        'train': {'identities': 0, 'samples': 0},
        'val': {'identities': 0, 'samples': 0}
    }
    
    for split in ['train', 'val']:
        dataset = create_reid_dataset(data_root, split)
        stats[split]['identities'] = len(dataset)
        stats[split]['samples'] = sum(len(images) for images in dataset.values())
        
        if dataset:
            samples_per_identity = [len(images) for images in dataset.values()]
            stats[split]['min_samples'] = min(samples_per_identity)
            stats[split]['max_samples'] = max(samples_per_identity)
            stats[split]['avg_samples'] = sum(samples_per_identity) / len(samples_per_identity)
    
    return stats


def validate_reid_dataset(data_root: str) -> Tuple[bool, List[str]]:
    """
    Validate ReID dataset structure and data quality.
    
    Args:
        data_root: Root directory containing extracted images
    
    Returns:
        Tuple of (is_valid, list_of_errors)
    """
    errors = []
    data_path = Path(data_root)
    
    # Check if train/val directories exist
    train_path = data_path / "train"
    val_path = data_path / "val"
    
    if not train_path.exists():
        errors.append(f"Train directory not found: {train_path}")
    if not val_path.exists():
        errors.append(f"Val directory not found: {val_path}")
    
    if errors:
        return False, errors
    
    # Check train set
    train_dataset = create_reid_dataset(data_root, "train")
    if len(train_dataset) == 0:
        errors.append("No training identities found")
    else:
        for identity_id, images in train_dataset.items():
            if len(images) < 10:
                errors.append(f"Identity {identity_id} has too few samples: {len(images)}")
    
    # Check val set
    val_dataset = create_reid_dataset(data_root, "val")
    if len(val_dataset) == 0:
        errors.append("No validation identities found")
    
    return len(errors) == 0, errors

