#!/usr/bin/env python3
"""
Train YOLO model with unified configuration.

This script loads training parameters from config.yaml and trains a YOLO model
on the prepared dataset.
"""

import argparse
import os
import os.path as osp
import sys
import yaml
import logging
import warnings
from ultralytics import YOLO

# Suppress warnings but keep training logs
warnings.filterwarnings('ignore')
# Don't suppress ultralytics logging - we want to see training progress
# logging.getLogger('ultralytics').setLevel(logging.WARNING)

# Filter out duplicate labels messages (but keep all training progress)
class DuplicateLabelsFilter:
    """Filter to suppress duplicate labels removed messages, but keep all training progress."""
    def __init__(self, original_stream):
        self.original_stream = original_stream
    
    def write(self, text):
        # Only filter out duplicate labels messages, everything else passes through
        if 'duplicate labels removed' in text.lower():
            return
        # Pass through all other output (including training progress, batches, epochs, etc.)
        self.original_stream.write(text)
    
    def flush(self):
        self.original_stream.flush()
    
    def __getattr__(self, name):
        return getattr(self.original_stream, name)

# Apply filter to stdout
sys.stdout = DuplicateLabelsFilter(sys.stdout)

# Set local yolo11n.pt path for AMP check to prevent downloading
# Create symlink in ultralytics weights directory if local model exists
yolo_finetune_dir = osp.dirname(osp.dirname(osp.abspath(__file__)))
local_yolo11n = osp.join(yolo_finetune_dir, "yolo11n.pt")

if osp.exists(local_yolo11n):
    # Get ultralytics weights directory (usually ~/.ultralytics/weights/)
    from pathlib import Path
    ultralytics_weights_dir = Path.home() / ".ultralytics" / "weights"
    ultralytics_weights_dir.mkdir(parents=True, exist_ok=True)
    
    # Create symlink to local yolo11n.pt if it doesn't exist
    symlink_path = ultralytics_weights_dir / "yolo11n.pt"
    if not symlink_path.exists():
        try:
            os.symlink(osp.abspath(local_yolo11n), str(symlink_path))
        except (OSError, FileExistsError):
            # Symlink already exists or creation failed, ignore
            pass


def main():
    parser = argparse.ArgumentParser(description="Train YOLO model")
    parser.add_argument("--config", type=str, default="config.yaml",
                       help="Path to config file")
    parser.add_argument("--data", type=str, default=None,
                       help="Override dataset YAML path from config")
    parser.add_argument("--model", type=str, default=None,
                       help="Override base model from config")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint to resume from")
    parser.add_argument("--epochs", type=int, default=None,
                       help="Override number of epochs")
    parser.add_argument("--imgsz", type=int, default=None,
                       help="Override image size")
    parser.add_argument("--batch", type=int, default=None,
                       help="Override batch size")
    parser.add_argument("--name", type=str, default=None,
                       help="Override experiment name")
    
    args = parser.parse_args()
    
    # Load config
    config_path = args.config
    if not osp.exists(config_path):
        config_path = osp.join(osp.dirname(osp.abspath(__file__)), "..", "config.yaml")
    
    if osp.exists(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    else:
        config = {}
    
    training_config = config.get("training", {})
    
    # Get parameters (command line overrides config)
    base_model = args.model or training_config.get("base_model", "yolov10x.pt")
    resume_from = args.resume or training_config.get("resume_from")
    data_yaml = args.data or training_config.get("data", "yolo_finetune/datasets/combined/dataset.yaml")
    
    # Training parameters
    train_params = {
        "data": data_yaml,
        "imgsz": args.imgsz or training_config.get("imgsz", 832),
        "epochs": args.epochs or training_config.get("epochs", 100),
        "batch": args.batch or training_config.get("batch", -1),
        "workers": training_config.get("workers", 8),
        "device": training_config.get("device", 0),
        "amp": training_config.get("amp", True),
        "lr0": training_config.get("lr0", 1e-3),
        "lrf": training_config.get("lrf", 0.01),
        "momentum": training_config.get("momentum", 0.937),
        "weight_decay": training_config.get("weight_decay", 0.0005),
        "patience": training_config.get("patience", 50),
        "rect": training_config.get("rect", True),
        "project": training_config.get("project", "yolo_finetune/runs/train"),
        "name": args.name or training_config.get("name", "yolo_fish_finetuned"),
        "verbose": True,  # Set to True to show batch training progress
    }
    
    # Add optional advanced parameters if present in config
    optional_params = [
        "warmup_epochs", "warmup_momentum", "warmup_bias_lr", "cos_lr",
        "close_mosaic", "erasing"
    ]
    for param in optional_params:
        if param in training_config:
            train_params[param] = training_config[param]
    
    # Note: When rect=True, YOLO automatically sets shuffle=False internally
    # The warning can be safely ignored as it's just informational
    
    # Augmentation parameters
    aug_config = training_config
    train_params.update({
        "augment": aug_config.get("augment", True),
        "hsv_h": aug_config.get("hsv_h", 0.015),
        "hsv_s": aug_config.get("hsv_s", 0.7),
        "hsv_v": aug_config.get("hsv_v", 0.4),
        "mosaic": aug_config.get("mosaic", 0.5),
        "mixup": aug_config.get("mixup", 0.1),
        "copy_paste": aug_config.get("copy_paste", 0.1),
        "degrees": aug_config.get("degrees", 10.0),
        "translate": aug_config.get("translate", 0.1),
        "scale": aug_config.get("scale", 0.5),
        "shear": aug_config.get("shear", 5.0),
        "perspective": aug_config.get("perspective", 0.0001),
        "flipud": aug_config.get("flipud", 0.0),
        "fliplr": aug_config.get("fliplr", 0.5),
    })
    
    # Load model
    if resume_from and osp.exists(resume_from):
        print(f"Resuming training from: {resume_from}")
        model = YOLO(resume_from)
    else:
        print(f"Loading base model: {base_model}")
        model = YOLO(base_model)
    
    # Validate dataset exists
    if not osp.exists(data_yaml):
        print(f"Error: Dataset YAML not found: {data_yaml}")
        return
    
    print(f"\nTraining configuration:")
    print(f"  Dataset: {data_yaml}")
    print(f"  Image size: {train_params['imgsz']}")
    print(f"  Epochs: {train_params['epochs']}")
    print(f"  Batch size: {train_params['batch']}")
    print(f"  Learning rate: {train_params['lr0']}")
    print(f"  Project: {train_params['project']}")
    print(f"  Name: {train_params['name']}")
    print()
    
    # Start training
    try:
        model.train(**train_params)
        print(f"\nTraining completed successfully!")
        print(f"Best weights: {train_params['project']}/{train_params['name']}/weights/best.pt")
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        raise


if __name__ == "__main__":
    main()

