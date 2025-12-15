#!/usr/bin/env python3
"""
Visualize evaluation results with plots and charts.
"""

import argparse
import os
import os.path as osp
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List


def load_evaluation_results(results_dir: str) -> Dict:
    """Load evaluation results from directory."""
    frame_object_path = osp.join(results_dir, 'evaluation_frame_object.csv')
    summary_path = osp.join(results_dir, 'evaluation_summary.json')
    
    if not osp.exists(frame_object_path):
        raise FileNotFoundError(f"Evaluation results not found: {frame_object_path}")
    
    df = pd.read_csv(frame_object_path)
    
    summary = {}
    if osp.exists(summary_path):
        with open(summary_path, 'r') as f:
            summary = json.load(f)
    
    return df, summary


def plot_tracking_accuracy_over_time(df: pd.DataFrame, output_path: str):
    """Plot tracking accuracy over time (frames)."""
    # Group by frame
    frame_stats = df.groupby('global_frame_id').agg({
        'is_tracking_correct': 'mean',
        'kp_covered_ratio': 'mean'
    }).reset_index()
    
    fig, axes = plt.subplots(2, 1, figsize=(15, 10))
    
    # Tracking accuracy over time
    axes[0].plot(frame_stats['global_frame_id'], frame_stats['is_tracking_correct'] * 100, 
                 linewidth=1, alpha=0.7, label='Tracking Accuracy')
    axes[0].axhline(y=frame_stats['is_tracking_correct'].mean() * 100, 
                    color='r', linestyle='--', label=f'Mean: {frame_stats["is_tracking_correct"].mean()*100:.1f}%')
    axes[0].set_xlabel('Frame ID')
    axes[0].set_ylabel('Tracking Accuracy (%)')
    axes[0].set_title('Tracking Accuracy Over Time')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].set_ylim(0, 100)
    
    # Keypoint coverage over time
    axes[1].plot(frame_stats['global_frame_id'], frame_stats['kp_covered_ratio'] * 100,
                 linewidth=1, alpha=0.7, label='Keypoint Coverage Rate', color='green')
    axes[1].axhline(y=frame_stats['kp_covered_ratio'].mean() * 100,
                    color='r', linestyle='--', label=f'Mean: {frame_stats["kp_covered_ratio"].mean()*100:.1f}%')
    axes[1].set_xlabel('Frame ID')
    axes[1].set_ylabel('Keypoint Coverage Rate (%)')
    axes[1].set_title('Keypoint Coverage Rate Over Time')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    axes[1].set_ylim(0, 100)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_per_object_metrics(df: pd.DataFrame, summary: Dict, output_path: str):
    """Plot per-object metrics."""
    per_object = summary.get('per_object', {})
    
    if len(per_object) == 0:
        print("Warning: No per-object metrics found")
        return
    
    obj_ids = sorted(per_object.keys())
    tas = [per_object[oid]['ta'] * 100 for oid in obj_ids]
    kcrs = [per_object[oid]['kcr'] * 100 for oid in obj_ids]
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    x = np.arange(len(obj_ids))
    width = 0.35
    
    axes[0].bar(x - width/2, tas, width, label='Tracking Accuracy', alpha=0.8)
    axes[0].bar(x + width/2, kcrs, width, label='Keypoint Coverage Rate', alpha=0.8)
    axes[0].set_xlabel('Object ID')
    axes[0].set_ylabel('Percentage (%)')
    axes[0].set_title('Per-Object Metrics')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f'Object {oid}' for oid in obj_ids])
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    axes[0].set_ylim(0, 100)
    
    # Coverage distribution
    coverage_ratios = df[df['kp_total_count'] > 0]['kp_covered_ratio'].values
    axes[1].hist(coverage_ratios * 100, bins=50, alpha=0.7, edgecolor='black')
    axes[1].axvline(x=coverage_ratios.mean() * 100, color='r', linestyle='--', 
                    label=f'Mean: {coverage_ratios.mean()*100:.1f}%')
    axes[1].set_xlabel('Keypoint Coverage Rate (%)')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Coverage Rate Distribution')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_keypoint_type_coverage(df: pd.DataFrame, output_path: str):
    """Plot coverage by keypoint type (chin, mouth, head, middle, tail)."""
    kp_types = ['chin', 'mouth', 'head', 'middle', 'tail']
    coverage_by_type = {}
    
    for kp_type in kp_types:
        col_name = f'{kp_type}_covered'
        if col_name in df.columns:
            # Only count frames where this keypoint exists
            valid_mask = df['kp_total_count'] > 0
            coverage_by_type[kp_type] = df[valid_mask][col_name].mean() * 100
    
    if len(coverage_by_type) == 0:
        print("Warning: No keypoint type coverage data found")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    types = list(coverage_by_type.keys())
    values = list(coverage_by_type.values())
    
    bars = ax.bar(types, values, alpha=0.8, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd'])
    ax.set_xlabel('Keypoint Type')
    ax.set_ylabel('Coverage Rate (%)')
    ax.set_title('Keypoint Coverage by Type')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%',
                ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def plot_confidence_based_coverage(df: pd.DataFrame, output_path: str):
    """Plot coverage by keypoint confidence level."""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    conf_levels = ['High (conf>0.8)', 'Medium (0.5<conf<=0.8)', 'Low (conf<=0.5)']
    conf_ratios = []
    
    # Calculate average coverage for each confidence level
    high_conf = df[df['kp_high_conf_count'] > 0]['kp_high_conf_ratio'].mean() * 100
    medium_conf = df[df['kp_medium_conf_count'] > 0]['kp_medium_conf_ratio'].mean() * 100
    low_conf = df[df['kp_low_conf_count'] > 0]['kp_low_conf_ratio'].mean() * 100
    
    conf_ratios = [high_conf if not np.isnan(high_conf) else 0,
                   medium_conf if not np.isnan(medium_conf) else 0,
                   low_conf if not np.isnan(low_conf) else 0]
    
    bars = ax.bar(conf_levels, conf_ratios, alpha=0.8, color=['#2ca02c', '#ff7f0e', '#d62728'])
    ax.set_xlabel('Confidence Level')
    ax.set_ylabel('Coverage Rate (%)')
    ax.set_title('Keypoint Coverage by Confidence Level')
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar, val in zip(bars, conf_ratios):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%',
                ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def compare_methods(results_dirs: List[str], output_path: str):
    """Compare multiple methods side by side."""
    methods_data = []
    
    for results_dir in results_dirs:
        method_name = Path(results_dir).name
        summary_path = osp.join(results_dir, 'evaluation_summary.json')
        
        if osp.exists(summary_path):
            with open(summary_path, 'r') as f:
                summary = json.load(f)
                methods_data.append({
                    'method': method_name,
                    'ta': summary.get('tracking_accuracy', 0) * 100,
                    'kcr': summary.get('keypoint_coverage_rate', 0) * 100,
                    'tp': summary.get('tracking_precision', 0) * 100,
                    'tr': summary.get('tracking_recall', 0) * 100
                })
    
    if len(methods_data) == 0:
        print("Warning: No method data found for comparison")
        return
    
    df = pd.DataFrame(methods_data)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    metrics = ['ta', 'kcr', 'tp', 'tr']
    titles = ['Tracking Accuracy', 'Keypoint Coverage Rate', 'Tracking Precision', 'Tracking Recall']
    
    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx // 2, idx % 2]
        bars = ax.bar(df['method'], df[metric], alpha=0.8)
        ax.set_ylabel('Percentage (%)')
        ax.set_title(title)
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3, axis='y')
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels
        for bar, val in zip(bars, df[metric]):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.1f}%',
                    ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize evaluation results"
    )
    parser.add_argument(
        '--results-dir',
        type=str,
        required=True,
        help='Directory containing evaluation results (evaluation_frame_object.csv, evaluation_summary.json)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for visualizations (default: same as results_dir)'
    )
    parser.add_argument(
        '--compare',
        type=str,
        nargs='+',
        default=None,
        help='Compare multiple methods (provide multiple results directories)'
    )
    
    args = parser.parse_args()
    
    # Get main directory
    script_dir = osp.dirname(osp.abspath(__file__))
    main_dir = osp.dirname(script_dir)
    os.chdir(main_dir)
    
    if args.compare:
        # Compare multiple methods
        output_dir = args.output_dir or osp.join(main_dir, 'metrics_evaluation', 'visualizations', 'comparison')
        os.makedirs(output_dir, exist_ok=True)
        
        compare_path = osp.join(output_dir, 'method_comparison.png')
        compare_methods(args.compare, compare_path)
    else:
        # Single method visualization
        output_dir = args.output_dir or args.results_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Load results
        df, summary = load_evaluation_results(args.results_dir)
        
        # Generate plots
        plot_tracking_accuracy_over_time(
            df, 
            osp.join(output_dir, 'tracking_accuracy_over_time.png')
        )
        
        plot_per_object_metrics(
            df, summary,
            osp.join(output_dir, 'per_object_metrics.png')
        )
        
        plot_keypoint_type_coverage(
            df,
            osp.join(output_dir, 'keypoint_type_coverage.png')
        )
        
        plot_confidence_based_coverage(
            df,
            osp.join(output_dir, 'confidence_based_coverage.png')
        )
        
        print(f"\nAll visualizations saved to: {output_dir}")


if __name__ == '__main__':
    main()

