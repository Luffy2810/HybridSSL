"""
BYOL Loss Function

BYOL uses a simple regression-based loss that measures the cosine similarity
between predictions and targets. Unlike SimCLR, it doesn't require negative pairs.
"""

import torch
import torch.nn.functional as F


def byol_loss(
    predictions: torch.Tensor, 
    targets: torch.Tensor
) -> torch.Tensor:
    """
    BYOL loss: Negative cosine similarity between predictions and targets.
    
    L = 2 - 2 * cos(predictions, targets.detach())
    
    The loss ranges from 0 (perfect alignment) to 4 (opposite directions).
    We detach targets to prevent gradient flow through the target network.
    
    Args:
        predictions: Predictions from online network + predictor [B, D]
        targets: Targets from target network (detached) [B, D]
    
    Returns:
        Scalar loss value (mean over batch)
    """
    # L2 normalize both predictions and targets
    predictions = F.normalize(predictions, dim=-1, p=2)
    targets = F.normalize(targets.detach(), dim=-1, p=2)
    
    # Cosine similarity
    cosine_sim = (predictions * targets).sum(dim=-1)
    
    # BYOL loss: 2 - 2 * cos_sim
    loss = 2 - 2 * cosine_sim
    
    return loss.mean()


def byol_loss_asymmetric(
    p1: torch.Tensor, 
    z2: torch.Tensor,
    p2: torch.Tensor, 
    z1: torch.Tensor
) -> torch.Tensor:
    """
    Asymmetric BYOL loss with both prediction directions.
    
    L = loss(p1, z2) + loss(p2, z1)
    
    where:
    - p1: prediction from online network on view 1
    - z2: projection from target network on view 2
    - p2: prediction from online network on view 2  
    - z1: projection from target network on view 1
    
    Args:
        p1: Predictions for view 1 [B, D]
        z2: Targets from view 2 [B, D]
        p2: Predictions for view 2 [B, D]
        z1: Targets from view 1 [B, D]
    
    Returns:
        Scalar loss value
    """
    loss1 = byol_loss(p1, z2)
    loss2 = byol_loss(p2, z1)
    return (loss1 + loss2) / 2
