#!/usr/bin/env python3
"""
Evaluate and compare ReID models.

Computes standard ReID metrics:
- Rank-1, Rank-5 accuracy
- mAP (Mean Average Precision)
- CMC curve
"""

import argparse
import os
import os.path as osp
import yaml
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path
import sys
sys.path.insert(0, osp.dirname(osp.dirname(osp.abspath(__file__))))

# Import from train script
reid_finetune_dir = osp.dirname(osp.dirname(osp.abspath(__file__)))
if reid_finetune_dir not in sys.path:
    sys.path.insert(0, reid_finetune_dir)
from scripts.train import FishReIDModel, FishReIDDataset
from torch.utils.data import DataLoader


def compute_rank_k_accuracy(
    query_features: np.ndarray,
    query_ids: np.ndarray,
    gallery_features: np.ndarray,
    gallery_ids: np.ndarray,
    k: int = 1
) -> float:
    """
    Compute Rank-k accuracy.
    
    Args:
        query_features: Query feature vectors [N_q, D]
        query_ids: Query identity labels [N_q]
        gallery_features: Gallery feature vectors [N_g, D]
        gallery_ids: Gallery identity labels [N_g]
        k: Rank k
    
    Returns:
        Rank-k accuracy
    """
    # Compute similarity matrix
    similarity = np.dot(query_features, gallery_features.T)  # [N_q, N_g]
    
    # Sort by similarity (descending)
    sorted_indices = np.argsort(-similarity, axis=1)
    
    # Check if correct identity is in top-k
    correct = 0
    for i in range(len(query_features)):
        top_k_indices = sorted_indices[i, :k]
        top_k_ids = gallery_ids[top_k_indices]
        
        # Check if query identity is in top-k
        if query_ids[i] in top_k_ids:
            correct += 1
    
    return correct / len(query_features) if len(query_features) > 0 else 0.0


def compute_map(
    query_features: np.ndarray,
    query_ids: np.ndarray,
    gallery_features: np.ndarray,
    gallery_ids: np.ndarray
) -> float:
    """
    Compute Mean Average Precision (mAP).
    
    Args:
        query_features: Query feature vectors [N_q, D]
        query_ids: Query identity labels [N_q]
        gallery_features: Gallery feature vectors [N_g, D]
        gallery_ids: Gallery identity labels [N_g]
    
    Returns:
        mAP score
    """
    # Compute similarity matrix
    similarity = np.dot(query_features, gallery_features.T)  # [N_q, N_g]
    
    # Sort by similarity (descending)
    sorted_indices = np.argsort(-similarity, axis=1)
    
    aps = []
    for i in range(len(query_features)):
        query_id = query_ids[i]
        
        # Get sorted gallery IDs
        sorted_gallery_ids = gallery_ids[sorted_indices[i]]
        
        # Compute AP for this query
        relevant = (sorted_gallery_ids == query_id).astype(float)
        if relevant.sum() == 0:
            continue
        
        # Cumulative sum for precision calculation
        cumsum = np.cumsum(relevant)
        precision = cumsum / np.arange(1, len(relevant) + 1)
        
        # Average precision
        ap = (precision * relevant).sum() / relevant.sum()
        aps.append(ap)
    
    return np.mean(aps) if aps else 0.0


def compute_cmc(
    query_features: np.ndarray,
    query_ids: np.ndarray,
    gallery_features: np.ndarray,
    gallery_ids: np.ndarray,
    max_rank: int = 20
) -> np.ndarray:
    """
    Compute Cumulative Matching Characteristics (CMC) curve.
    
    Args:
        query_features: Query feature vectors [N_q, D]
        query_ids: Query identity labels [N_q]
        gallery_features: Gallery feature vectors [N_g, D]
        gallery_ids: Gallery identity labels [N_g]
        max_rank: Maximum rank to compute
    
    Returns:
        CMC curve [max_rank]
    """
    # Compute similarity matrix
    similarity = np.dot(query_features, gallery_features.T)  # [N_q, N_g]
    
    # Sort by similarity (descending)
    sorted_indices = np.argsort(-similarity, axis=1)
    
    # Compute CMC
    cmc = np.zeros(max_rank)
    for i in range(len(query_features)):
        query_id = query_ids[i]
        sorted_gallery_ids = gallery_ids[sorted_indices[i]]
        
        # Find rank of first correct match
        matches = np.where(sorted_gallery_ids == query_id)[0]
        if len(matches) > 0:
            rank = matches[0]
            if rank < max_rank:
                cmc[rank:] += 1
    
    cmc = cmc / len(query_features) if len(query_features) > 0 else cmc
    return cmc


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract features and identities from dataset.
    
    Args:
        model: ReID model
        dataloader: DataLoader
        device: Device
    
    Returns:
        Tuple of (features, identities)
    """
    model.eval()
    all_features = []
    all_identities = []
    
    with torch.no_grad():
        for images, identity in tqdm(dataloader, desc="Extracting features"):
            images = images.to(device)
            features = model(images)
            all_features.append(features.cpu().numpy())
            all_identities.append(identity.numpy())
    
    features = np.concatenate(all_features, axis=0)
    identities = np.concatenate(all_identities, axis=0)
    
    return features, identities


def evaluate_single_model(
    model_path: Optional[str],
    model_name: str,
    data_root: str,
    training_config: Dict,
    eval_config: Dict,
    device: torch.device,
    main_dir: str
) -> Dict:
    """
    Evaluate a single model.
    
    Returns:
        Dictionary with evaluation results
    """
    # Check if model exists, if not use ImageNet pretrained as baseline
    use_baseline = False
    if not model_path or not osp.exists(model_path):
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")
        print(f"Warning: Model not found: {model_path}")
        print("Using ImageNet pretrained ResNet50 as baseline (no ReID training)...")
        use_baseline = True
    else:
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"Path: {model_path}")
        print(f"{'='*60}")
    
    # Load model
    if use_baseline:
        model = FishReIDModel(
            backbone=training_config.get('backbone', 'resnet50'),
            feature_dim=training_config.get('feature_dim', 256),
            pretrained=True  # Use ImageNet pretrained weights
        )
    else:
        model = FishReIDModel(
            backbone=training_config.get('backbone', 'resnet50'),
            feature_dim=training_config.get('feature_dim', 256),
            pretrained=False
        )
        
        checkpoint = torch.load(model_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    # Load test dataset
    print("\nLoading test dataset...")
    test_dataset = FishReIDDataset(data_root, split="val", augment=False)
    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4
    )
    
    # Extract features
    print("Extracting features...")
    features, identities = evaluate_model(model, test_loader, device)
    
    print(f"Extracted {len(features)} features from {len(np.unique(identities))} identities")
    
    # Split into query and gallery (for ReID evaluation)
    # Use first sample of each identity as query, rest as gallery
    query_indices = []
    gallery_indices = []
    
    for identity_id in np.unique(identities):
        identity_indices = np.where(identities == identity_id)[0]
        if len(identity_indices) > 1:
            query_indices.append(identity_indices[0])
            gallery_indices.extend(identity_indices[1:].tolist())
    
    query_features = features[query_indices]
    query_ids = identities[query_indices]
    gallery_features = features[gallery_indices]
    gallery_ids = identities[gallery_indices]
    
    print(f"Query: {len(query_features)} samples")
    print(f"Gallery: {len(gallery_features)} samples")
    
    # Compute metrics
    print("Computing metrics...")
    
    rank1 = compute_rank_k_accuracy(query_features, query_ids, gallery_features, gallery_ids, k=1)
    rank5 = compute_rank_k_accuracy(query_features, query_ids, gallery_features, gallery_ids, k=5)
    map_score = compute_map(query_features, query_ids, gallery_features, gallery_ids)
    cmc = compute_cmc(query_features, query_ids, gallery_features, gallery_ids, max_rank=20)
    
    # Determine output directory name
    if use_baseline:
        output_model_name = "baseline_imagenet"
    else:
        output_model_name = osp.splitext(osp.basename(model_path))[0] if model_path else model_name
    
    # Save results
    output_dir = Path(eval_config.get('output_dir', 'reID_finetune/runs/evaluation')) / output_model_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        'model_name': model_name,
        'model_path': model_path if not use_baseline else 'ImageNet Pretrained',
        'use_baseline': use_baseline,
        'rank1': rank1,
        'rank5': rank5,
        'map': map_score,
        'cmc': cmc.tolist()
    }
    
    import json
    with open(output_dir / 'evaluation_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot CMC curve
    if eval_config.get('save_visualizations', True):
        plt.figure(figsize=(10, 6))
        ranks = np.arange(1, len(cmc) + 1)
        plt.plot(ranks, cmc * 100, 'b-', linewidth=2, marker='o', markersize=4)
        plt.xlabel('Rank', fontsize=12)
        plt.ylabel('Matching Rate (%)', fontsize=12)
        plt.title(f'CMC Curve - {model_name}', fontsize=14)
        plt.grid(True, alpha=0.3)
        plt.xlim(1, len(cmc))
        plt.ylim(0, 100)
        plt.savefig(output_dir / 'cmc_curve.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    # Print results
    print(f"\nResults:")
    print(f"  Rank-1 Accuracy: {rank1*100:.2f}%")
    print(f"  Rank-5 Accuracy: {rank5*100:.2f}%")
    print(f"  mAP: {map_score*100:.2f}%")
    print(f"  Results saved to: {output_dir / 'evaluation_results.json'}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate ReID models")
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Configuration file path (default: reID_finetune/config.yaml relative to main directory)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Model checkpoint path (overrides config, evaluates single model)'
    )
    parser.add_argument(
        '--data-root',
        type=str,
        default=None,
        help='Dataset root directory (overrides config)'
    )
    
    args = parser.parse_args()
    
    # Get main project directory first (for config path resolution)
    script_dir = osp.dirname(osp.abspath(__file__))
    reid_finetune_dir = osp.dirname(script_dir)
    main_dir = osp.dirname(reid_finetune_dir)  # Main project directory
    
    # Load configuration
    if args.config:
        config_path = args.config
        if not osp.isabs(config_path):
            config_path = osp.join(main_dir, config_path)
    else:
        config_path = osp.join(main_dir, 'reID_finetune', 'config.yaml')
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    eval_config = config.get('evaluation', {})
    training_config = config.get('training', {})
    data_config = config.get('data_extraction', {})
    
    # Change to main directory (all paths relative to main directory)
    os.chdir(main_dir)
    
    # Get paths (all relative to main directory)
    data_root = args.data_root or data_config.get('output_dir', 'reID_finetune/datasets/extracted')
    
    # Device
    device = torch.device(f"cuda:{training_config.get('device', '0')}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Evaluate models
    all_results = []
    
    if args.model:
        # Single model evaluation (command line override)
        result = evaluate_single_model(
            model_path=args.model,
            model_name="custom_model",
            data_root=data_root,
            training_config=training_config,
            eval_config=eval_config,
            device=device,
            main_dir=main_dir
        )
        all_results.append(result)
    else:
        # Evaluate all models from config
        models_config = eval_config.get('models', [])
        
        if not models_config:
            print("Warning: No models specified in config. Using ImageNet baseline...")
            models_config = [{'name': 'baseline', 'path': None}]
        
        for model_cfg in models_config:
            model_name = model_cfg.get('name', 'unknown')
            model_path = model_cfg.get('path')
            
            result = evaluate_single_model(
                model_path=model_path,
                model_name=model_name,
                data_root=data_root,
                training_config=training_config,
                eval_config=eval_config,
                device=device,
                main_dir=main_dir
            )
            all_results.append(result)
    
    # Print comparison if multiple models
    if len(all_results) > 1:
        print("\n" + "="*60)
        print("Model Comparison")
        print("="*60)
        print(f"{'Model':<30} {'Rank-1':<12} {'Rank-5':<12} {'mAP':<12}")
        print("-"*60)
        for result in all_results:
            model_name = result['model_name']
            rank1 = result['rank1'] * 100
            rank5 = result['rank5'] * 100
            map_score = result['map'] * 100
            print(f"{model_name:<30} {rank1:>10.2f}% {rank5:>10.2f}% {map_score:>10.2f}%")
        
        # Save comparison
        output_dir = Path(eval_config.get('output_dir', 'reID_finetune/runs/evaluation'))
        output_dir.mkdir(parents=True, exist_ok=True)
        
        comparison = {
            'models': all_results,
            'summary': {
                'best_rank1': max(r['rank1'] for r in all_results),
                'best_rank5': max(r['rank5'] for r in all_results),
                'best_map': max(r['map'] for r in all_results)
            }
        }
        
        import json
        with open(output_dir / 'model_comparison.json', 'w') as f:
            json.dump(comparison, f, indent=2)
        
        print(f"\nComparison saved to: {output_dir / 'model_comparison.json'}")
        
        # Plot comparison CMC curves
        if eval_config.get('save_visualizations', True):
            plt.figure(figsize=(12, 8))
            for result in all_results:
                cmc = np.array(result['cmc'])
                ranks = np.arange(1, len(cmc) + 1)
                plt.plot(ranks, cmc * 100, linewidth=2, marker='o', markersize=4, 
                        label=result['model_name'])
            
            plt.xlabel('Rank', fontsize=12)
            plt.ylabel('Matching Rate (%)', fontsize=12)
            plt.title('CMC Curve Comparison', fontsize=14)
            plt.grid(True, alpha=0.3)
            plt.legend(fontsize=10)
            plt.xlim(1, 20)
            plt.ylim(0, 100)
            plt.savefig(output_dir / 'cmc_comparison.png', dpi=150, bbox_inches='tight')
            print(f"Comparison CMC curve saved to: {output_dir / 'cmc_comparison.png'}")
            plt.close()


if __name__ == '__main__':
    main()

