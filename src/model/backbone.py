"""
Backbone Architecture for HybridSSL

This module provides the shared backbone components used by both BYOL and SimCLR stages:
- ResNet18 feature extractor
- Projection head (MLP)
- Predictor head (for BYOL)
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from collections import OrderedDict


class ResNet18Backbone(nn.Module):
    """
    ResNet18 backbone for feature extraction.
    Outputs 512-dimensional features before the classification head.
    """
    
    def __init__(self, pretrained: bool = False):
        super(ResNet18Backbone, self).__init__()
        
        if pretrained:
            resnet = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            resnet = resnet18(weights=None)
        
        # Remove the final FC layer, keep everything else
        self.encoder = nn.Sequential(*list(resnet.children())[:-1])
        self.feature_dim = resnet.fc.in_features  # 512
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [B, 3, H, W]
        
        Returns:
            Features of shape [B, 512]
        """
        features = self.encoder(x)
        features = features.view(features.size(0), -1)
        return features


class ProjectionHead(nn.Module):
    """
    MLP Projection Head: projects features to a lower-dimensional space
    for contrastive learning.
    
    Architecture: Linear → BN → ReLU → Linear
    """
    
    def __init__(
        self, 
        in_dim: int = 512, 
        hidden_dim: int = 256, 
        out_dim: int = 128
    ):
        super(ProjectionHead, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )
        
        self.out_dim = out_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features of shape [B, in_dim]
        
        Returns:
            Projections of shape [B, out_dim]
        """
        return self.net(x)


class PredictorHead(nn.Module):
    """
    BYOL Predictor Head: asymmetric network that predicts target projections.
    
    This breaks the symmetry between online and target networks, which is
    crucial for BYOL to avoid collapse.
    
    Architecture: Linear → BN → ReLU → Linear
    """
    
    def __init__(
        self, 
        in_dim: int = 128, 
        hidden_dim: int = 256, 
        out_dim: int = 128
    ):
        super(PredictorHead, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input projections of shape [B, in_dim]
        
        Returns:
            Predictions of shape [B, out_dim]
        """
        return self.net(x)


class HybridEncoder(nn.Module):
    """
    Complete encoder combining backbone + projection head.
    
    Used as:
    - Online network in BYOL (with predictor on top)
    - Shared encoder in SimCLR stage
    """
    
    def __init__(
        self,
        pretrained: bool = False,
        projection_dim: int = 128,
        hidden_dim: int = 256
    ):
        super(HybridEncoder, self).__init__()
        
        self.backbone = ResNet18Backbone(pretrained=pretrained)
        self.projector = ProjectionHead(
            in_dim=self.backbone.feature_dim,
            hidden_dim=hidden_dim,
            out_dim=projection_dim
        )
        
        self.feature_dim = self.backbone.feature_dim
        self.projection_dim = projection_dim
    
    def forward(
        self, 
        x: torch.Tensor, 
        return_features: bool = False
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [B, 3, H, W]
            return_features: If True, also return backbone features
        
        Returns:
            If return_features:
                (features [B, 512], projections [B, projection_dim])
            Else:
                projections [B, projection_dim]
        """
        features = self.backbone(x)
        projections = self.projector(features)
        
        if return_features:
            return features, projections
        return projections
    
    def get_backbone(self) -> ResNet18Backbone:
        """Returns the backbone for feature extraction (useful for linear eval)"""
        return self.backbone
