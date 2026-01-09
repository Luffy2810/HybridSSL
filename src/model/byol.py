"""
BYOL (Bootstrap Your Own Latent) Model Implementation

BYOL learns representations without negative pairs by using:
1. Online network: encoder + projector + predictor
2. Target network: encoder + projector (EMA of online network)

The online network is trained to predict the target network's representations,
while the target network is updated via exponential moving average.

Reference: https://arxiv.org/abs/2006.07733
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from .backbone import HybridEncoder, PredictorHead


class BYOLModel(nn.Module):
    """
    Complete BYOL model with online and target networks.
    
    Key features:
    - Asymmetric architecture (predictor only on online network)
    - EMA updates for target network
    - No negative pairs required
    """
    
    def __init__(
        self,
        projection_dim: int = 128,
        hidden_dim: int = 256,
        predictor_hidden_dim: int = 256,
        momentum: float = 0.99,
        pretrained: bool = False
    ):
        super(BYOLModel, self).__init__()
        
        self.momentum = momentum
        
        # Online network
        self.online_encoder = HybridEncoder(
            pretrained=pretrained,
            projection_dim=projection_dim,
            hidden_dim=hidden_dim
        )
        self.predictor = PredictorHead(
            in_dim=projection_dim,
            hidden_dim=predictor_hidden_dim,
            out_dim=projection_dim
        )
        
        # Target network (EMA of online network, no gradients)
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self._freeze_target_network()
    
    def _freeze_target_network(self):
        """Freeze target network parameters (no gradient updates)"""
        for param in self.target_encoder.parameters():
            param.requires_grad = False
    
    @torch.no_grad()
    def update_target_network(self, momentum: Optional[float] = None):
        """
        Update target network using exponential moving average.
        
        target_params = momentum * target_params + (1 - momentum) * online_params
        
        Args:
            momentum: Optional override for momentum value
        """
        m = momentum if momentum is not None else self.momentum
        
        for online_param, target_param in zip(
            self.online_encoder.parameters(),
            self.target_encoder.parameters()
        ):
            target_param.data = m * target_param.data + (1.0 - m) * online_param.data
    
    def forward(
        self, 
        x1: torch.Tensor, 
        x2: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for BYOL training.
        
        Args:
            x1: First augmented view [B, 3, H, W]
            x2: Second augmented view [B, 3, H, W]
        
        Returns:
            Tuple of (prediction1, prediction2, target1, target2)
            Each of shape [B, projection_dim]
        """
        # Online network forward
        z1_online = self.online_encoder(x1)
        z2_online = self.online_encoder(x2)
        
        # Predictions from online network
        p1 = self.predictor(z1_online)
        p2 = self.predictor(z2_online)
        
        # Target network forward (no gradients)
        with torch.no_grad():
            z1_target = self.target_encoder(x1)
            z2_target = self.target_encoder(x2)
        
        return p1, p2, z1_target, z2_target
    
    def get_representations(
        self, 
        x: torch.Tensor,
        use_target: bool = False
    ) -> torch.Tensor:
        """
        Get representations (projections) for input images.
        
        Args:
            x: Input images [B, 3, H, W]
            use_target: If True, use target network instead of online
        
        Returns:
            Projections of shape [B, projection_dim]
        """
        if use_target:
            with torch.no_grad():
                return self.target_encoder(x)
        return self.online_encoder(x)
    
    def get_features(
        self, 
        x: torch.Tensor,
        use_target: bool = False
    ) -> torch.Tensor:
        """
        Get backbone features (before projection) for linear evaluation.
        
        Args:
            x: Input images [B, 3, H, W]
            use_target: If True, use target network instead of online
        
        Returns:
            Features of shape [B, 512]
        """
        encoder = self.target_encoder if use_target else self.online_encoder
        with torch.no_grad():
            features, _ = encoder(x, return_features=True)
        return features


def byol_loss_symmetric(
    p1: torch.Tensor, 
    p2: torch.Tensor,
    z1: torch.Tensor, 
    z2: torch.Tensor
) -> torch.Tensor:
    """
    Symmetric BYOL loss.
    
    L = loss(p1, z2) + loss(p2, z1)
    
    where loss(p, z) = 2 - 2 * cos(p, z.detach())
    
    Args:
        p1: Predictions from view 1 [B, D]
        p2: Predictions from view 2 [B, D]
        z1: Targets from view 1 [B, D]
        z2: Targets from view 2 [B, D]
    
    Returns:
        Scalar loss value
    """
    # Normalize
    p1 = F.normalize(p1, dim=-1)
    p2 = F.normalize(p2, dim=-1)
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    
    # Symmetric loss: view1 predicts view2, and vice versa
    loss = 2 - 2 * (p1 * z2.detach()).sum(dim=-1).mean()
    loss += 2 - 2 * (p2 * z1.detach()).sum(dim=-1).mean()
    
    return loss / 2  # Average the two directions
