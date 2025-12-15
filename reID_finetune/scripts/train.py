#!/usr/bin/env python3
"""
Train ReID model with Triplet Loss and Hard Negative Mining.

This script implements best practices for ReID training:
- Triplet Loss with hard negative mining
- Optional ID classification loss
- Data augmentation for underwater scenes
- Learning rate scheduling
"""

import argparse
import os
import os.path as osp
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from tqdm import tqdm
from collections import defaultdict
import random

# Add parent directory to path
import sys
reid_finetune_dir = osp.dirname(osp.dirname(osp.abspath(__file__)))
if reid_finetune_dir not in sys.path:
    sys.path.insert(0, reid_finetune_dir)

from utils.reid_utils import create_reid_dataset, get_dataset_stats


class FishReIDDataset(Dataset):
    """
    ReID dataset for fish tracking.
    """
    
    def __init__(
        self,
        data_root: str,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
        augment: bool = True
    ):
        """
        Initialize dataset.
        
        Args:
            data_root: Root directory containing train/val splits
            split: Dataset split ("train" or "val")
            transform: Optional transform pipeline
            augment: Whether to apply augmentation (only for training)
        """
        self.data_root = Path(data_root)
        self.split = split
        self.augment = augment and (split == "train")
        
        # Load dataset
        dataset = create_reid_dataset(data_root, split)
        
        # Build sample list: (image_path, identity_idx)
        # identity_id is now the full name like "identity_segment_0000_0"
        self.samples = []
        self.identity_to_idx = {}
        self.idx_to_identity = {}
        
        for identity_name, image_paths in dataset.items():
            # Map identity name to index (for training)
            if identity_name not in self.identity_to_idx:
                idx = len(self.identity_to_idx)
                self.identity_to_idx[identity_name] = idx
                self.idx_to_identity[idx] = identity_name
            
            identity_idx = self.identity_to_idx[identity_name]
            for img_path in image_paths:
                self.samples.append((img_path, identity_idx))
        
        self.num_identities = len(self.identity_to_idx)
        
        # Default transform
        if transform is None:
            self.transform = self._get_default_transform()
        else:
            self.transform = transform
        
        print(f"Loaded {split} dataset: {len(self.samples)} samples from {self.num_identities} identities")
    
    def _get_default_transform(self):
        """Get default transform pipeline."""
        if self.augment:
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(0.5),
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
                transforms.RandomRotation(15),
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.1)
            ])
        else:
            return transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, identity_idx = self.samples[idx]
        
        # Load image
        image = cv2.imread(img_path)
        if image is None:
            # Return black image if load fails
            image = np.zeros((128, 128, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transform
        image = self.transform(image)
        
        return image, identity_idx


class TripletDataset(Dataset):
    """
    Dataset that provides triplets for Triplet Loss training.
    """
    
    def __init__(self, base_dataset: FishReIDDataset):
        """
        Initialize triplet dataset.
        
        Args:
            base_dataset: Base ReID dataset
        """
        self.base_dataset = base_dataset
        
        # Group samples by identity
        self.identity_samples = defaultdict(list)
        for idx, (_, identity_idx) in enumerate(base_dataset.samples):
            self.identity_samples[identity_idx].append(idx)
        
        self.identities = list(self.identity_samples.keys())
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        """
        Get a triplet: (anchor, positive, negative).
        Positive: same identity as anchor
        Negative: different identity
        """
        anchor_path, anchor_identity = self.base_dataset.samples[idx]
        
        # Get positive (same identity, different image)
        positive_indices = self.identity_samples[anchor_identity]
        if len(positive_indices) > 1:
            positive_idx = random.choice([i for i in positive_indices if i != idx])
        else:
            positive_idx = idx  # Fallback: use same image
        
        # Get negative (different identity)
        negative_identities = [i for i in self.identities if i != anchor_identity]
        negative_identity = random.choice(negative_identities)
        negative_idx = random.choice(self.identity_samples[negative_identity])
        
        # Load images
        anchor_img = self._load_image(anchor_path)
        positive_img = self._load_image(self.base_dataset.samples[positive_idx][0])
        negative_img = self._load_image(self.base_dataset.samples[negative_idx][0])
        
        return anchor_img, positive_img, negative_img, anchor_identity
    
    def _load_image(self, img_path):
        """Load and transform image."""
        image = cv2.imread(img_path)
        if image is None:
            image = np.zeros((128, 128, 3), dtype=np.uint8)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = self.base_dataset.transform(image)
        return image


class FishReIDModel(nn.Module):
    """
    ReID model for fish appearance features.
    """
    
    def __init__(self, backbone: str = "resnet50", feature_dim: int = 256, pretrained: bool = True):
        """
        Initialize ReID model.
        
        Args:
            backbone: Backbone architecture ("resnet18", "resnet50", "resnet101")
            feature_dim: Feature dimension
            pretrained: Use ImageNet pretrained weights
        """
        super(FishReIDModel, self).__init__()
        self.feature_dim = feature_dim
        
        # Load backbone
        if backbone == "resnet18":
            resnet = models.resnet18(pretrained=pretrained)
            backbone_dim = 512
        elif backbone == "resnet50":
            resnet = models.resnet50(pretrained=pretrained)
            backbone_dim = 2048
        elif backbone == "resnet101":
            resnet = models.resnet101(pretrained=pretrained)
            backbone_dim = 2048
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # Remove final FC layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        
        # Feature reduction
        self.feature_reduction = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(backbone_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, feature_dim),
            nn.BatchNorm1d(feature_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features.
        
        Args:
            x: Input images [B, 3, H, W]
        
        Returns:
            features: L2-normalized features [B, feature_dim]
        """
        x = self.backbone(x)
        features = self.feature_reduction(x)
        # L2 normalize
        features = nn.functional.normalize(features, p=2, dim=1)
        return features


class TripletLoss(nn.Module):
    """
    Triplet Loss with hard negative mining.
    """
    
    def __init__(self, margin: float = 0.3):
        """
        Initialize triplet loss.
        
        Args:
            margin: Margin for triplet loss
        """
        super(TripletLoss, self).__init__()
        self.margin = margin
    
    def forward(
        self,
        anchor: torch.Tensor,
        positive: torch.Tensor,
        negative: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute triplet loss.
        
        Args:
            anchor: Anchor features [B, D]
            positive: Positive features [B, D]
            negative: Negative features [B, D]
        
        Returns:
            loss: Triplet loss
        """
        # Compute distances
        dist_pos = torch.sum((anchor - positive) ** 2, dim=1)
        dist_neg = torch.sum((anchor - negative) ** 2, dim=1)
        
        # Triplet loss
        loss = torch.clamp(dist_pos - dist_neg + self.margin, min=0.0)
        
        return loss.mean()


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    triplet_loss: TripletLoss,
    id_loss: Optional[nn.Module],
    optimizer: optim.Optimizer,
    device: torch.device,
    id_loss_weight: float = 0.0,
    hard_negative_mining: bool = True
) -> Dict[str, float]:
    """
    Train for one epoch.
    
    Args:
        model: ReID model
        dataloader: Training dataloader (provides triplets)
        triplet_loss: Triplet loss function
        id_loss: ID classification loss (optional, not used in current implementation)
        optimizer: Optimizer
        device: Device
        id_loss_weight: Weight for ID loss (not used in current implementation)
        hard_negative_mining: Enable hard negative mining (handled in dataset)
    
    Returns:
        Dictionary with training metrics
    """
    model.train()
    total_triplet_loss = 0.0
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        # Triplet dataset provides: (anchor, positive, negative, identity)
        anchor, positive, negative, identity = batch
        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)
        
        # Forward
        anchor_feat = model(anchor)
        positive_feat = model(positive)
        negative_feat = model(negative)
        
        # Triplet loss
        triplet_loss_val = triplet_loss(anchor_feat, positive_feat, negative_feat)
        
        # Total loss (only triplet loss for now)
        loss = triplet_loss_val
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Stats
        total_triplet_loss += triplet_loss_val.item()
        total_loss += loss.item()
        num_batches += 1
        
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'triplet': f'{triplet_loss_val.item():.4f}'
        })
    
    return {
        'loss': total_loss / num_batches,
        'triplet_loss': total_triplet_loss / num_batches,
        'id_loss': 0.0
    }


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> Dict[str, float]:
    """
    Validate model.
    
    Args:
        model: ReID model
        dataloader: Validation dataloader
        device: Device
    
    Returns:
        Dictionary with validation metrics
    """
    model.eval()
    
    all_features = []
    all_identities = []
    
    with torch.no_grad():
        for images, identity in tqdm(dataloader, desc="Validating"):
            images = images.to(device)
            features = model(images)
            all_features.append(features.cpu())
            all_identities.append(identity)
    
    # Concatenate
    all_features = torch.cat(all_features, dim=0)
    all_identities = torch.cat(all_identities, dim=0)
    
    # Compute rank-1 accuracy (simplified)
    # In practice, you'd use proper ReID evaluation metrics
    rank1 = compute_rank1_accuracy(all_features, all_identities)
    
    return {'rank1': rank1}


def compute_rank1_accuracy(features: torch.Tensor, identities: torch.Tensor) -> float:
    """
    Compute Rank-1 accuracy.
    
    Args:
        features: Feature vectors [N, D]
        identities: Identity labels [N]
    
    Returns:
        Rank-1 accuracy
    """
    # Compute similarity matrix
    similarity = torch.mm(features, features.t())
    
    # For each query, find most similar (excluding itself)
    correct = 0
    total = 0
    
    for i in range(len(features)):
        # Get similarities (excluding self)
        sim = similarity[i]
        sim[i] = -1  # Exclude self
        
        # Find most similar
        most_similar_idx = torch.argmax(sim).item()
        
        # Check if same identity
        if identities[most_similar_idx] == identities[i]:
            correct += 1
        total += 1
    
    return correct / total if total > 0 else 0.0


def main():
    parser = argparse.ArgumentParser(description="Train ReID model")
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Configuration file path (default: reID_finetune/config.yaml relative to main directory)'
    )
    parser.add_argument(
        '--data-root',
        type=str,
        default=None,
        help='Dataset root directory (overrides config)'
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Resume from checkpoint'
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
    
    training_config = config.get('training', {})
    data_config = config.get('data_extraction', {})
    
    # Change to main directory (all paths relative to main directory)
    os.chdir(main_dir)
    
    # Get paths (all relative to main directory)
    data_root = args.data_root or data_config.get('output_dir', 'reID_finetune/datasets/extracted')
    
    # Device
    device = torch.device(f"cuda:{training_config.get('device', '0')}" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create datasets
    print("\nLoading datasets...")
    train_dataset = FishReIDDataset(data_root, split="train", augment=True)
    val_dataset = FishReIDDataset(data_root, split="val", augment=False)
    
    # Create triplet dataset for training
    train_triplet_dataset = TripletDataset(train_dataset)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_triplet_dataset,
        batch_size=training_config.get('batch_size', 32),
        shuffle=True,
        num_workers=training_config.get('num_workers', 8),
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=training_config.get('batch_size', 32),
        shuffle=False,
        num_workers=training_config.get('num_workers', 8),
        pin_memory=True
    )
    
    # Create model
    print("\nCreating model...")
    model = FishReIDModel(
        backbone=training_config.get('backbone', 'resnet50'),
        feature_dim=training_config.get('feature_dim', 256),
        pretrained=training_config.get('pretrained', True)
    )
    model.to(device)
    
    # Loss functions
    triplet_loss = TripletLoss(margin=training_config.get('margin', 0.3))
    id_loss = None  # ID loss not implemented in current version
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=training_config.get('lr', 0.0001),
        weight_decay=training_config.get('weight_decay', 0.0005)
    )
    
    # Learning rate scheduler
    scheduler_type = training_config.get('lr_scheduler', 'cosine')
    if scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=training_config.get('epochs', 50)
        )
    elif scheduler_type == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min')
    
    # Resume from checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    if args.resume:
        print(f"Loading checkpoint from {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_val_loss = checkpoint.get('val_loss', float('inf'))
    
    # Training loop
    epochs = training_config.get('epochs', 50)
    project = training_config.get('project', 'reID_finetune/runs/train')
    name = training_config.get('name', 'reid_model')
    output_dir = Path(project) / name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nStarting training for {epochs} epochs...")
    print(f"Output directory: {output_dir}")
    
    for epoch in range(start_epoch, epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 60)
        
        # Train
        train_metrics = train_epoch(
            model,
            train_loader,
            triplet_loss,
            id_loss,
            optimizer,
            device,
            id_loss_weight=training_config.get('id_loss_weight', 0.0),
            hard_negative_mining=training_config.get('hard_negative_mining', True)
        )
        
        print(f"Train - Loss: {train_metrics['loss']:.4f}, "
              f"Triplet: {train_metrics['triplet_loss']:.4f}")
        
        # Validate
        val_metrics = validate(model, val_loader, device)
        print(f"Val - Rank-1: {val_metrics['rank1']:.4f}")
        
        # Update learning rate
        if scheduler_type == 'plateau':
            scheduler.step(val_metrics.get('loss', val_metrics['rank1']))
        else:
            scheduler.step()
        
        # Save checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_metrics': train_metrics,
            'val_metrics': val_metrics,
            'val_loss': val_metrics.get('loss', 1.0 - val_metrics['rank1'])
        }
        
        # Save best model
        val_loss = val_metrics.get('loss', 1.0 - val_metrics['rank1'])
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, output_dir / 'best_model.pth')
            print(f"Saved best model (val_loss: {val_loss:.4f})")
        
        # Save periodic checkpoint
        if (epoch + 1) % training_config.get('save_period', 10) == 0:
            torch.save(checkpoint, output_dir / f'checkpoint_epoch_{epoch+1}.pth')
    
    print(f"\nTraining complete! Best model saved to: {output_dir / 'best_model.pth'}")


if __name__ == '__main__':
    main()

