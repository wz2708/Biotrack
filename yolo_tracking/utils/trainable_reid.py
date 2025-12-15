"""
Trainable ReID model for fish tracking.
Lightweight CNN-based appearance feature extractor.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision import transforms
import numpy as np
import cv2
from typing import Optional, Tuple, List
from pathlib import Path


class FishReIDModel(nn.Module):
    """
    Lightweight ReID model for fish appearance features.
    Based on ResNet18 backbone with feature dimension reduction.
    """
    
    def __init__(self, feature_dim: int = 128, pretrained: bool = True):
        super(FishReIDModel, self).__init__()
        self.feature_dim = feature_dim
        
        # Use ResNet18 as backbone
        resnet = models.resnet18(pretrained=pretrained)
        # Remove the final fully connected layer
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        
        # Feature reduction layers
        self.feature_reduction = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, feature_dim),
            nn.BatchNorm1d(feature_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract appearance features.
        
        Args:
            x: Input images [B, 3, H, W]
            
        Returns:
            features: Normalized features [B, feature_dim]
        """
        x = self.backbone(x)
        features = self.feature_reduction(x)
        # L2 normalize
        features = F.normalize(features, p=2, dim=1)
        return features


class TrainableReIDExtractor:
    """
    Trainable ReID feature extractor for fish tracking.
    Can be trained on fish data and used for appearance-based matching.
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        feature_dim: int = 128,
        device: str = 'cuda:0',
        image_size: Tuple[int, int] = (128, 128)
    ):
        """
        Initialize ReID extractor.
        
        Args:
            model_path: Path to trained model weights (.pth file)
            feature_dim: Dimension of output features
            device: Device to run on ('cuda:0', 'cpu', etc.)
            image_size: Input image size (height, width)
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size
        self.feature_dim = feature_dim
        
        # Initialize model
        self.model = FishReIDModel(feature_dim=feature_dim, pretrained=True)
        self.model.to(self.device)
        self.model.eval()
        
        # Load weights if provided
        if model_path and Path(model_path).exists():
            print(f"Loading ReID model from: {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            print("ReID model loaded successfully")
        else:
            print("Using pretrained ResNet18 (not fine-tuned on fish data)")
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
    
    def extract_from_frame(
        self, 
        frame: np.ndarray, 
        bboxes: List[np.ndarray]
    ) -> List[Optional[np.ndarray]]:
        """
        Extract ReID features for multiple bboxes from a frame.
        
        Args:
            frame: Input frame (BGR format)
            bboxes: List of bboxes [x1, y1, x2, y2]
            
        Returns:
            List of feature vectors (or None if extraction failed)
        """
        features = []
        
        for bbox in bboxes:
            feature = self._extract_single(frame, bbox)
            features.append(feature)
        
        return features
    
    def _extract_single(
        self, 
        frame: np.ndarray, 
        bbox: np.ndarray
    ) -> Optional[np.ndarray]:
        """
        Extract feature for a single bbox.
        
        Args:
            frame: Input frame (BGR format)
            bbox: Bbox [x1, y1, x2, y2]
            
        Returns:
            Feature vector or None if extraction failed
        """
        x1, y1, x2, y2 = map(int, bbox)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(frame.shape[1], x2)
        y2 = min(frame.shape[0], y2)
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        # Crop and preprocess
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        
        try:
            # Convert BGR to RGB
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            
            # Transform
            tensor = self.transform(crop_rgb).unsqueeze(0).to(self.device)
            
            # Extract feature
            with torch.no_grad():
                feature = self.model(tensor)
                feature = feature.cpu().numpy().flatten()
            
            return feature
        except Exception as e:
            print(f"Error extracting ReID feature: {e}")
            return None
    
    def compute_similarity(
        self, 
        feature1: Optional[np.ndarray], 
        feature2: Optional[np.ndarray]
    ) -> float:
        """
        Compute cosine similarity between two features.
        
        Args:
            feature1: First feature vector
            feature2: Second feature vector
            
        Returns:
            Similarity score [0, 1] (1 = identical, 0 = different)
        """
        if feature1 is None or feature2 is None:
            return 0.0
        
        # Cosine similarity (features are already L2 normalized)
        similarity = np.dot(feature1, feature2)
        # Clamp to [0, 1] range
        similarity = max(0.0, min(1.0, similarity))
        return float(similarity)

