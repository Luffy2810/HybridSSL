"""
Neural Clustering Objective

A differentiable clustering-based contrastive objective that combines:
1. Learnable cluster centroids in embedding space
2. Soft cluster assignments via temperature-scaled softmax
3. Multi-component loss for clustering-aware representation learning

This objective encourages:
- Intra-cluster compactness (embeddings close to their cluster centroids)
- Inter-cluster separation (centroids pushed apart)
- Augmentation consistency (different views assigned to same cluster)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class NeuralClustering(nn.Module):
    """
    Differentiable Neural Clustering Module.
    
    Maintains learnable cluster centroids and provides a clustering-based
    contrastive loss for self-supervised learning.
    
    The loss combines three components:
    1. Compactness: Pull embeddings toward their assigned cluster centroids
    2. Separation: Push cluster centroids apart from each other
    3. Consistency: Ensure augmented views are assigned to the same cluster
    """
    
    def __init__(
        self,
        num_clusters: int = 100,
        embedding_dim: int = 128,
        temperature: float = 0.1,
        compactness_weight: float = 1.0,
        separation_weight: float = 0.1,
        consistency_weight: float = 0.5,
        use_sinkhorn: bool = True,
        sinkhorn_iterations: int = 3
    ):
        """
        Args:
            num_clusters: Number of cluster centroids (K)
            embedding_dim: Dimension of embeddings (D)
            temperature: Temperature for soft assignments
            compactness_weight: Weight for compactness loss
            separation_weight: Weight for separation loss
            consistency_weight: Weight for consistency loss
            use_sinkhorn: If True, use Sinkhorn-Knopp for balanced assignments
            sinkhorn_iterations: Number of Sinkhorn iterations
        """
        super(NeuralClustering, self).__init__()
        
        self.num_clusters = num_clusters
        self.embedding_dim = embedding_dim
        self.temperature = temperature
        self.compactness_weight = compactness_weight
        self.separation_weight = separation_weight
        self.consistency_weight = consistency_weight
        self.use_sinkhorn = use_sinkhorn
        self.sinkhorn_iterations = sinkhorn_iterations
        
        # Learnable cluster centroids
        self.centroids = nn.Parameter(
            torch.randn(num_clusters, embedding_dim)
        )
        # Initialize centroids on unit sphere
        with torch.no_grad():
            self.centroids.data = F.normalize(self.centroids.data, dim=1)
    
    def compute_soft_assignments(
        self, 
        embeddings: torch.Tensor,
        temperature: Optional[float] = None
    ) -> torch.Tensor:
        """
        Compute soft cluster assignments using temperature-scaled softmax.
        
        Args:
            embeddings: Input embeddings [B, D]
            temperature: Optional temperature override
        
        Returns:
            Soft assignments [B, K]
        """
        t = temperature if temperature is not None else self.temperature
        
        # Normalize embeddings and centroids
        embeddings = F.normalize(embeddings, dim=1)
        centroids = F.normalize(self.centroids, dim=1)
        
        # Compute similarity to centroids
        similarity = torch.mm(embeddings, centroids.t()) / t  # [B, K]
        
        if self.use_sinkhorn:
            # Sinkhorn-Knopp for balanced assignments
            assignments = self._sinkhorn(similarity)
        else:
            assignments = F.softmax(similarity, dim=1)
        
        return assignments
    
    def _sinkhorn(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Sinkhorn-Knopp algorithm for balanced soft assignments.
        
        This prevents cluster collapse by encouraging uniform cluster usage.
        
        Args:
            logits: Similarity logits [B, K]
        
        Returns:
            Balanced soft assignments [B, K]
        """
        Q = torch.exp(logits)  # [B, K]
        B, K = Q.shape
        
        # Normalize to get doubly stochastic matrix
        for _ in range(self.sinkhorn_iterations):
            # Row normalization
            Q = Q / Q.sum(dim=1, keepdim=True).clamp(min=1e-8)
            # Column normalization (target: uniform over batch)
            Q = Q / Q.sum(dim=0, keepdim=True).clamp(min=1e-8)
        
        # Re-normalize rows to get valid probability distribution
        Q = Q / Q.sum(dim=1, keepdim=True).clamp(min=1e-8)
        
        return Q
    
    def compactness_loss(
        self, 
        embeddings: torch.Tensor,
        assignments: torch.Tensor
    ) -> torch.Tensor:
        """
        Intra-cluster compactness loss.
        
        Pulls embeddings toward their assigned cluster centroids.
        
        L_compact = -mean(log(softmax_similarity_to_assigned_centroid))
        
        Args:
            embeddings: Input embeddings [B, D]
            assignments: Soft assignments [B, K]
        
        Returns:
            Scalar compactness loss
        """
        # Normalize
        embeddings = F.normalize(embeddings, dim=1)
        centroids = F.normalize(self.centroids, dim=1)
        
        # Compute weighted centroid for each embedding based on assignments
        # weighted_centroid[i] = sum_k(assignments[i,k] * centroids[k])
        weighted_centroids = torch.mm(assignments, centroids)  # [B, D]
        weighted_centroids = F.normalize(weighted_centroids, dim=1)
        
        # Similarity between embeddings and their weighted centroids
        similarity = (embeddings * weighted_centroids).sum(dim=1)  # [B]
        
        # Loss: -log of similarity (higher similarity = lower loss)
        loss = -torch.log(similarity.clamp(min=1e-8)).mean()
        
        return loss
    
    def separation_loss(self) -> torch.Tensor:
        """
        Inter-cluster separation loss.
        
        Pushes cluster centroids apart from each other.
        
        L_separation = mean(max_similarity_between_centroid_pairs)
        
        Returns:
            Scalar separation loss
        """
        # Normalize centroids
        centroids = F.normalize(self.centroids, dim=1)  # [K, D]
        
        # Compute pairwise similarity between centroids
        similarity = torch.mm(centroids, centroids.t())  # [K, K]
        
        # Mask diagonal (self-similarity = 1)
        mask = torch.eye(self.num_clusters, device=centroids.device)
        similarity = similarity - mask * 2  # Set diagonal to -1
        
        # Penalize high similarity between different centroids
        # Use mean of positive similarities
        positive_sim = F.relu(similarity)
        loss = positive_sim.sum() / (self.num_clusters * (self.num_clusters - 1))
        
        return loss
    
    def consistency_loss(
        self,
        assignments1: torch.Tensor,
        assignments2: torch.Tensor
    ) -> torch.Tensor:
        """
        Augmentation consistency loss.
        
        Ensures that different augmented views of the same image are assigned
        to the same cluster.
        
        L_consistency = KL(assignments1 || assignments2) + KL(assignments2 || assignments1)
        
        Args:
            assignments1: Soft assignments for view 1 [B, K]
            assignments2: Soft assignments for view 2 [B, K]
        
        Returns:
            Scalar consistency loss
        """
        # Symmetric KL divergence
        kl_12 = F.kl_div(
            assignments1.log().clamp(min=-1e8),
            assignments2,
            reduction='batchmean'
        )
        kl_21 = F.kl_div(
            assignments2.log().clamp(min=-1e8),
            assignments1,
            reduction='batchmean'
        )
        
        return (kl_12 + kl_21) / 2
    
    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        return_assignments: bool = False
    ) -> torch.Tensor:
        """
        Compute the complete neural clustering loss.
        
        Args:
            z1: Projections from view 1 [B, D]
            z2: Projections from view 2 [B, D]
            return_assignments: If True, also return cluster assignments
        
        Returns:
            Scalar loss, or (loss, assignments1, assignments2) if return_assignments
        """
        # Compute soft cluster assignments for both views
        assignments1 = self.compute_soft_assignments(z1)
        assignments2 = self.compute_soft_assignments(z2)
        
        # Compute loss components
        compact_loss = (
            self.compactness_loss(z1, assignments1) +
            self.compactness_loss(z2, assignments2)
        ) / 2
        
        sep_loss = self.separation_loss()
        
        cons_loss = self.consistency_loss(assignments1, assignments2)
        
        # Combined loss
        total_loss = (
            self.compactness_weight * compact_loss +
            self.separation_weight * sep_loss +
            self.consistency_weight * cons_loss
        )
        
        if return_assignments:
            return total_loss, assignments1, assignments2
        
        return total_loss
    
    def get_cluster_assignments(
        self, 
        embeddings: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get hard cluster assignments for embeddings.
        
        Args:
            embeddings: Input embeddings [B, D]
        
        Returns:
            Tuple of (hard_assignments [B], soft_assignments [B, K])
        """
        with torch.no_grad():
            soft = self.compute_soft_assignments(embeddings)
            hard = soft.argmax(dim=1)
        
        return hard, soft
    
    @torch.no_grad()
    def update_centroids_ema(
        self, 
        embeddings: torch.Tensor,
        momentum: float = 0.9
    ):
        """
        Update centroids using exponential moving average of batch means.
        
        This can be used alongside gradient updates for more stable centroid evolution.
        
        Args:
            embeddings: Batch embeddings [B, D]
            momentum: EMA momentum (higher = slower update)
        """
        embeddings = F.normalize(embeddings, dim=1)
        soft_assignments = self.compute_soft_assignments(embeddings)
        
        # Compute new centroid estimates as weighted mean of embeddings
        # new_centroid[k] = sum_i(assignments[i,k] * embeddings[i]) / sum_i(assignments[i,k])
        weighted_sum = torch.mm(soft_assignments.t(), embeddings)  # [K, D]
        assignment_sum = soft_assignments.sum(dim=0, keepdim=True).t()  # [K, 1]
        new_centroids = weighted_sum / assignment_sum.clamp(min=1e-8)
        new_centroids = F.normalize(new_centroids, dim=1)
        
        # EMA update
        self.centroids.data = (
            momentum * self.centroids.data +
            (1 - momentum) * new_centroids
        )
        self.centroids.data = F.normalize(self.centroids.data, dim=1)
