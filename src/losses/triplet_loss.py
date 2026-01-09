"""
Truncated Triplet Loss

A margin-based triplet loss with gradient truncation to prevent explosion during
training. This is especially useful in early training stages where hard negatives
can cause very large gradients.

The truncation mechanism caps the maximum loss value, providing more stable gradients
while still encouraging proper embedding organization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


def pairwise_distances(x: torch.Tensor, y: torch.Tensor = None) -> torch.Tensor:
    """
    Compute pairwise Euclidean distances.
    
    Args:
        x: First set of embeddings [N, D]
        y: Second set of embeddings [M, D]. If None, computes distances within x.
    
    Returns:
        Distance matrix [N, M] or [N, N] if y is None
    """
    if y is None:
        y = x
    
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * x.y^T
    x_sq = (x ** 2).sum(dim=1, keepdim=True)  # [N, 1]
    y_sq = (y ** 2).sum(dim=1, keepdim=True)  # [M, 1]
    
    dist_sq = x_sq + y_sq.t() - 2 * torch.mm(x, y.t())
    dist_sq = torch.clamp(dist_sq, min=0.0)  # Numerical stability
    
    return torch.sqrt(dist_sq + 1e-8)


def truncated_triplet_loss(
    anchor: torch.Tensor,
    positive: torch.Tensor,
    negative: torch.Tensor,
    margin: float = 1.0,
    truncation: float = 10.0,
    distance_type: str = 'euclidean'
) -> torch.Tensor:
    """
    Truncated Triplet Loss for stable training.
    
    L = min(max(d(a,p) - d(a,n) + margin, 0), truncation)
    
    The truncation prevents gradient explosion when:
    - Hard negatives are extremely far from anchors
    - Training is unstable in early stages
    - Outlier samples cause large gradients
    
    Args:
        anchor: Anchor embeddings [B, D]
        positive: Positive embeddings [B, D]
        negative: Hard negative embeddings [B, D]
        margin: Triplet margin (default: 1.0)
        truncation: Maximum loss value to prevent gradient explosion (default: 10.0)
        distance_type: 'euclidean' or 'cosine'
    
    Returns:
        Scalar loss value (mean over batch)
    """
    if distance_type == 'euclidean':
        # Euclidean distance
        d_ap = F.pairwise_distance(anchor, positive)  # [B]
        d_an = F.pairwise_distance(anchor, negative)  # [B]
    elif distance_type == 'cosine':
        # Cosine distance = 1 - cosine_similarity
        anchor = F.normalize(anchor, dim=-1)
        positive = F.normalize(positive, dim=-1)
        negative = F.normalize(negative, dim=-1)
        
        d_ap = 1 - (anchor * positive).sum(dim=-1)  # [B]
        d_an = 1 - (anchor * negative).sum(dim=-1)  # [B]
    else:
        raise ValueError(f"Unknown distance type: {distance_type}")
    
    # Standard triplet loss with margin
    loss = d_ap - d_an + margin
    loss = F.relu(loss)  # max(loss, 0)
    
    # Truncation for stability
    loss = torch.clamp(loss, max=truncation)
    
    return loss.mean()


def hard_negative_mining(
    embeddings: torch.Tensor,
    labels: Optional[torch.Tensor] = None,
    augmented_pairs: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Mine hard negatives from a batch of embeddings.
    
    Hard negatives are samples that are close to the anchor in embedding space
    but belong to a different class (or are different samples in SSL).
    
    In SSL (no labels), we treat augmented pairs as positives and all other
    samples as potential negatives.
    
    Args:
        embeddings: Batch embeddings [2B, D] (paired augmentations) or [B, D]
        labels: Optional class labels [B]. If None, assumes SSL mode.
        augmented_pairs: If True, assumes embeddings are [z1; z2] concatenated
    
    Returns:
        Tuple of (anchors, positives, hard_negatives) each of shape [B, D]
    """
    device = embeddings.device
    
    if augmented_pairs:
        batch_size = embeddings.shape[0] // 2
        z1 = embeddings[:batch_size]  # [B, D]
        z2 = embeddings[batch_size:]  # [B, D]
        
        # Anchors and positives are paired augmentations
        anchors = z1
        positives = z2
        
        # Compute distances to find hard negatives
        # For each anchor z1[i], find the closest sample that is NOT z2[i]
        distances = pairwise_distances(z1, embeddings)  # [B, 2B]
        
        # Mask out the positive (z2[i] is at index batch_size + i)
        mask = torch.eye(batch_size, device=device)
        mask = torch.cat([mask, mask], dim=1)  # [B, 2B] - mask self and positive
        distances = distances + mask * 1e9
        
        # Find hard negatives (closest non-positive)
        hard_neg_indices = distances.argmin(dim=1)  # [B]
        hard_negatives = embeddings[hard_neg_indices]
        
    else:
        # Supervised mode with labels
        if labels is None:
            raise ValueError("Labels required when augmented_pairs=False")
        
        batch_size = embeddings.shape[0]
        distances = pairwise_distances(embeddings)  # [B, B]
        
        # Create masks for positives (same label) and negatives (different label)
        labels = labels.view(-1, 1)
        pos_mask = (labels == labels.t()).float()
        neg_mask = 1 - pos_mask
        
        # Mask diagonal (self)
        diag_mask = torch.eye(batch_size, device=device)
        pos_mask = pos_mask - diag_mask
        
        # Find hardest positive (furthest same-class sample)
        pos_distances = distances * pos_mask + (1 - pos_mask) * 1e9
        hard_pos_indices = pos_distances.argmax(dim=1)
        
        # Find hardest negative (closest different-class sample)
        neg_distances = distances * neg_mask + (1 - neg_mask) * 1e9
        hard_neg_indices = neg_distances.argmin(dim=1)
        
        anchors = embeddings
        positives = embeddings[hard_pos_indices]
        hard_negatives = embeddings[hard_neg_indices]
    
    return anchors, positives, hard_negatives


class TruncatedTripletLoss(nn.Module):
    """
    Truncated Triplet Loss module with configurable mining strategy.
    """
    
    def __init__(
        self,
        margin: float = 1.0,
        truncation: float = 10.0,
        distance_type: str = 'euclidean',
        mine_hard_negatives: bool = True
    ):
        super(TruncatedTripletLoss, self).__init__()
        
        self.margin = margin
        self.truncation = truncation
        self.distance_type = distance_type
        self.mine_hard_negatives = mine_hard_negatives
    
    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute truncated triplet loss for paired augmentations.
        
        Args:
            z1: Projections from view 1 [B, D]
            z2: Projections from view 2 [B, D]
        
        Returns:
            Scalar loss value
        """
        if self.mine_hard_negatives:
            # Concatenate and mine hard negatives
            embeddings = torch.cat([z1, z2], dim=0)
            anchors, positives, negatives = hard_negative_mining(
                embeddings, augmented_pairs=True
            )
        else:
            # Use random negatives (roll by 1)
            anchors = z1
            positives = z2
            negatives = torch.roll(z2, shifts=1, dims=0)
        
        return truncated_triplet_loss(
            anchors, positives, negatives,
            margin=self.margin,
            truncation=self.truncation,
            distance_type=self.distance_type
        )
