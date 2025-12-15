#!/usr/bin/env python3
"""
Evaluate YOLO models and compare performance.

This script evaluates one or more YOLO models on a test dataset,
generates visualizations, and saves detection results.
"""

import argparse
import os
import os.path as osp
import csv
import glob
import yaml
import cv2
from pathlib import Path
from ultralytics import YOLO
from typing import List, Dict
from tqdm import tqdm

# Add parent directory to path for imports
import sys
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))


def evaluate_model(model_path: str, data_yaml: str, test_images_dir: str,
                  output_dir: str, tag: str, imgsz: int = 960,
                  conf: float = 0.25, iou: float = 0.6, device: int = 0,
                  save_visualizations: bool = True, save_csv: bool = True):
    """
    Evaluate a YOLO model and save results.
    
    Args:
        model_path: Path to model checkpoint
        data_yaml: Path to dataset YAML
        test_images_dir: Directory with test images (optional)
        output_dir: Output directory for results
        tag: Tag for this model (e.g., "pretrained", "finetuned")
        imgsz: Input image size
        conf: Confidence threshold
        iou: IoU threshold for NMS
        device: GPU device ID
        save_visualizations: Whether to save visualization images
        save_csv: Whether to save detection CSV
    """
    if not osp.exists(model_path):
        print(f"Error: Model not found: {model_path}")
        return None
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nEvaluating model: {tag}")
    print(f"  Model: {model_path}")
    
    # Load model
    model = YOLO(model_path)
    
    # Validation metrics
    metrics = model.val(
        data=data_yaml,
        imgsz=imgsz,
        iou=iou,
        conf=conf,
        device=device,
        plots=False,
        verbose=False
    )
    
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    
    results = {
        "tag": tag,
        "model_path": model_path,
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }
    
    # Inference on test images if provided
    if test_images_dir and osp.exists(test_images_dir):
        vis_dir = osp.join(output_dir, f"{tag}_visualizations")
        csv_path = osp.join(output_dir, f"{tag}_detections.csv")
        
        if save_visualizations:
            os.makedirs(vis_dir, exist_ok=True)
        
        img_files = sorted(glob.glob(osp.join(test_images_dir, "*.jpg")) +
                          glob.glob(osp.join(test_images_dir, "*.png")))
        
        if img_files:
            detections = []
            
            for img_path in tqdm(img_files, desc=f"  Processing {len(img_files)} images"):
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                # Run inference
                pred = model.predict(
                    source=img,
                    imgsz=imgsz,
                    conf=conf,
                    iou=iou,
                    verbose=False
                )[0]
                
                # Visualize
                vis_img = img.copy()
                for box in pred.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf_score = float(box.conf[0].item())
                    cls_id = int(box.cls[0].item())
                    
                    cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(vis_img, f"{cls_id}:{conf_score:.2f}",
                               (x1, max(0, y1 - 6)),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
                    detections.append({
                        "image": Path(img_path).name,
                        "cls": cls_id,
                        "conf": conf_score,
                        "x": x1,
                        "y": y1,
                        "w": x2 - x1,
                        "h": y2 - y1
                    })
                
                if save_visualizations:
                    out_path = osp.join(vis_dir, Path(img_path).name)
                    cv2.imwrite(out_path, vis_img)
            
            # Save CSV
            if save_csv and detections:
                with open(csv_path, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=["image", "cls", "conf", "x", "y", "w", "h"])
                    writer.writeheader()
                    writer.writerows(detections)
                
                print(f"  Detections saved: {csv_path}")
            
            if save_visualizations:
                print(f"  Visualizations saved: {vis_dir}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLO models")
    parser.add_argument("--config", type=str, default="config.yaml",
                       help="Path to config file")
    parser.add_argument("--models", type=str, nargs="+", default=None,
                       help="List of model paths to evaluate (overrides config)")
    parser.add_argument("--data", type=str, default=None,
                       help="Override dataset YAML from config")
    parser.add_argument("--test-images", type=str, default=None,
                       help="Override test images directory from config")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="Override output directory from config")
    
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
    
    eval_config = config.get("evaluation", {})
    
    # Get model list
    if args.models:
        models = [{"name": f"model_{i}", "path": path} for i, path in enumerate(args.models)]
    else:
        models = eval_config.get("models", [])
    
    if not models:
        print("Error: No models specified")
        return
    
    data_yaml = args.data or eval_config.get("test_data", "yolo_finetune/datasets/combined/dataset.yaml")
    test_images_dir = args.test_images or eval_config.get("test_images_dir")
    output_dir = args.output_dir or eval_config.get("output_dir", "yolo_finetune/runs/evaluation")
    
    imgsz = eval_config.get("imgsz", 960)
    conf = eval_config.get("conf", 0.25)
    iou = eval_config.get("iou", 0.6)
    device = eval_config.get("device", 0)
    save_vis = eval_config.get("save_visualizations", True)
    save_csv = eval_config.get("save_csv", True)
    
    print(f"Evaluating {len(models)} model(s)")
    print(f"Dataset: {data_yaml}")
    print(f"Output: {output_dir}\n")
    
    # Evaluate each model
    all_results = []
    for model_info in models:
        if isinstance(model_info, dict):
            tag = model_info.get("name", "model")
            model_path = model_info.get("path")
        else:
            tag = f"model_{len(all_results)}"
            model_path = model_info
        
        results = evaluate_model(
            model_path=model_path,
            data_yaml=data_yaml,
            test_images_dir=test_images_dir,
            output_dir=output_dir,
            tag=tag,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            device=device,
            save_visualizations=save_vis,
            save_csv=save_csv
        )
        
        if results:
            all_results.append(results)
    
    # Print comparison
    if len(all_results) > 1:
        print("\n" + "=" * 60)
        print("Model Comparison")
        print("=" * 60)
        print(f"{'Model':<20} {'mAP50':<10} {'mAP50-95':<10}")
        print("-" * 60)
        for r in all_results:
            print(f"{r['tag']:<20} {r['map50']:<10.4f} {r['map50_95']:<10.4f}")
        print("=" * 60)
    
    print(f"\nEvaluation completed. Results saved to: {output_dir}")


if __name__ == "__main__":
    main()

