"""
SimCLR (Simple Contrastive Learning of Representations) Model Implementation

SimCLR learns representations by maximizing agreement between differently
augmented views of the same image using a contrastive loss.

Reference: https://arxiv.org/abs/2002.05709
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from .backbone import HybridEncoder


class SimCLRModel(nn.Module):
    """
    SimCLR model wrapper for contrastive learning.
    
    Can be initialized from:
    1. Scratch (new encoder)
    2. Pre-trained BYOL encoder (for stage 2 fine-tuning)
    """
    
    def __init__(
        self,
        encoder: HybridEncoder = None,
        projection_dim: int = 128,
        hidden_dim: int = 256,
        pretrained: bool = False
    ):
        """
        Args:
            encoder: Pre-trained HybridEncoder (from BYOL). If None, creates new one.
            projection_dim: Dimension of projection output
            hidden_dim: Hidden dimension in projection head
            pretrained: Use ImageNet pretrained backbone (only if encoder is None)
        """
        super(SimCLRModel, self).__init__()
        
        if encoder is not None:
            self.encoder = encoder
        else:
            self.encoder = HybridEncoder(
                pretrained=pretrained,
                projection_dim=projection_dim,
                hidden_dim=hidden_dim
            )
        
        self.projection_dim = self.encoder.projection_dim
    
    def forward(
        self, 
        x1: torch.Tensor, 
        x2: torch.Tensor,
        return_features: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for SimCLR training.
        
        Args:
            x1: First augmented view [B, 3, H, W]
            x2: Second augmented view [B, 3, H, W]
            return_features: If True, also return backbone features
        
        Returns:
            If return_features:
                ((features1, z1), (features2, z2))
            Else:
                (z1, z2) - projections for each view
        """
        if return_features:
            f1, z1 = self.encoder(x1, return_features=True)
            f2, z2 = self.encoder(x2, return_features=True)
            return (f1, z1), (f2, z2)
        
        z1 = self.encoder(x1)
        z2 = self.encoder(x2)
        return z1, z2
    
    def get_representations(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get representations (projections) for input images.
        
        Args:
            x: Input images [B, 3, H, W]
        
        Returns:
            Projections of shape [B, projection_dim]
        """
        return self.encoder(x)
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get backbone features (before projection) for linear evaluation.
        
        Args:
            x: Input images [B, 3, H, W]
        
        Returns:
            Features of shape [B, 512]
        """
        with torch.no_grad():
            features, _ = self.encoder(x, return_features=True)
        return features
    
    @classmethod
    def from_byol(cls, byol_model, use_target: bool = False):
        """
        Create SimCLR model from a trained BYOL model.
        
        Args:
            byol_model: Trained BYOLModel instance
            use_target: If True, use target encoder (more stable). 
                       If False, use online encoder (more recent).
        
        Returns:
            SimCLRModel initialized with BYOL's encoder
        """
        if use_target:
            encoder = byol_model.target_encoder
        else:
            encoder = byol_model.online_encoder
        
        return cls(encoder=encoder)
