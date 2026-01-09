"""
SimCLR NT-Xent (Normalized Temperature-scaled Cross Entropy) Loss

The contrastive loss that forms the backbone of SimCLR, treating one positive pair
against 2(N-1) negative pairs in a batch of N samples.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def nt_xent_loss(
    z1: torch.Tensor, 
    z2: torch.Tensor, 
    temperature: float = 0.07
) -> torch.Tensor:
    """
    NT-Xent (Normalized Temperature-scaled Cross Entropy) loss.
    
    For each anchor, the positive is its augmented pair, and negatives are
    all other samples in the batch (including their augmentations).
    
    Args:
        z1: Projections from view 1 [B, D]
        z2: Projections from view 2 [B, D]
        temperature: Temperature parameter for scaling similarities
    
    Returns:
        Scalar loss value
    """
    batch_size = z1.shape[0]
    device = z1.device
    
    # L2 normalize
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    
    # Concatenate: [z1_0, z1_1, ..., z1_B, z2_0, z2_1, ..., z2_B]
    z = torch.cat([z1, z2], dim=0)  # [2B, D]
    
    # Compute pairwise similarity matrix
    sim_matrix = torch.mm(z, z.t()) / temperature  # [2B, 2B]
    
    # Create mask for positive pairs
    # For index i in [0, B), its positive is at index i + B
    # For index i in [B, 2B), its positive is at index i - B
    labels = torch.cat([
        torch.arange(batch_size, 2 * batch_size, device=device),
        torch.arange(0, batch_size, device=device)
    ])
    
    # Mask out self-similarities (diagonal)
    mask = torch.eye(2 * batch_size, device=device, dtype=torch.bool)
    sim_matrix = sim_matrix.masked_fill(mask, float('-inf'))
    
    # Cross-entropy loss
    loss = F.cross_entropy(sim_matrix, labels)
    
    return loss


class NTXentLoss(nn.Module):
    """
    NT-Xent loss as a module for more flexibility.
    
    Supports:
    - Configurable temperature
    - Optional memory bank for larger effective batch size
    """
    
    def __init__(self, temperature: float = 0.07):
        super(NTXentLoss, self).__init__()
        self.temperature = temperature
    
    def forward(
        self, 
        z1: torch.Tensor, 
        z2: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            z1: Projections from view 1 [B, D]
            z2: Projections from view 2 [B, D]
        
        Returns:
            Scalar loss value
        """
        return nt_xent_loss(z1, z2, self.temperature)


def nt_xent_loss_with_negatives(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negatives: torch.Tensor,
    temperature: float = 0.07
) -> torch.Tensor:
    """
    NT-Xent loss with explicit negative samples.
    
    Useful when negatives come from a memory bank or clustered samples.
    
    Args:
        anchor: Anchor embeddings [B, D]
        positive: Positive embeddings [B, D]
        negatives: Negative embeddings [B, K, D] or [K, D] (shared negatives)
        temperature: Temperature scaling
    
    Returns:
        Scalar loss value
    """
    batch_size = anchor.shape[0]
    device = anchor.device
    
    # Normalize
    anchor = F.normalize(anchor, dim=-1)
    positive = F.normalize(positive, dim=-1)
    negatives = F.normalize(negatives, dim=-1)
    
    # Positive similarity: [B]
    pos_sim = (anchor * positive).sum(dim=-1) / temperature
    
    # Negative similarity
    if negatives.dim() == 2:
        # Shared negatives: [K, D] -> [B, K]
        neg_sim = torch.mm(anchor, negatives.t()) / temperature
    else:
        # Per-sample negatives: [B, K, D] -> [B, K]
        neg_sim = torch.bmm(
            anchor.unsqueeze(1), 
            negatives.transpose(1, 2)
        ).squeeze(1) / temperature
    
    # Concatenate for softmax: [B, 1 + K]
    logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
    
    # Labels: positive is always at index 0
    labels = torch.zeros(batch_size, device=device, dtype=torch.long)
    
    loss = F.cross_entropy(logits, labels)
    
    return loss
