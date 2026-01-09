"""
Combined Loss Module

Unified loss manager that combines all loss functions with configurable weights
for each training stage.

Stage 1 (BYOL): Only BYOL loss
Stage 2 (SimCLR+): NT-Xent + Truncated Triplet + Neural Clustering
"""

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple

from .byol_loss import byol_loss_asymmetric
from .simclr_loss import nt_xent_loss
from .triplet_loss import TruncatedTripletLoss
from .clustering_loss import NeuralClustering


class CombinedLoss(nn.Module):
    """
    Combined loss for HybridSSL training.
    
    Supports two modes:
    1. BYOL mode: Only BYOL regression loss
    2. SimCLR+ mode: Weighted combination of NT-Xent, Triplet, and Clustering losses
    """
    
    def __init__(
        self,
        # SimCLR
        temperature: float = 0.07,
        weight_ntxent: float = 1.0,
        # Triplet
        triplet_margin: float = 1.0,
        triplet_truncation: float = 10.0,
        weight_triplet: float = 0.1,
        # Clustering
        num_clusters: int = 100,
        embedding_dim: int = 128,
        cluster_temperature: float = 0.1,
        weight_cluster: float = 0.1,
        # Options
        use_triplet: bool = True,
        use_clustering: bool = True
    ):
        super(CombinedLoss, self).__init__()
        
        # Weights
        self.weight_ntxent = weight_ntxent
        self.weight_triplet = weight_triplet
        self.weight_cluster = weight_cluster
        
        # Flags
        self.use_triplet = use_triplet
        self.use_clustering = use_clustering
        
        # Loss parameters
        self.temperature = temperature
        
        # Triplet loss module
        if use_triplet:
            self.triplet_loss = TruncatedTripletLoss(
                margin=triplet_margin,
                truncation=triplet_truncation,
                distance_type='cosine',
                mine_hard_negatives=True
            )
        
        # Clustering module
        if use_clustering:
            self.clustering = NeuralClustering(
                num_clusters=num_clusters,
                embedding_dim=embedding_dim,
                temperature=cluster_temperature,
                use_sinkhorn=True
            )
    
    def byol_forward(
        self,
        p1: torch.Tensor,
        p2: torch.Tensor,
        z1: torch.Tensor,
        z2: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Forward for BYOL stage.
        
        Args:
            p1, p2: Predictions from online network
            z1, z2: Projections from target network
        
        Returns:
            (total_loss, loss_dict)
        """
        loss = byol_loss_asymmetric(p1, z2, p2, z1)
        
        return loss, {'byol': loss.item()}
    
    def simclr_forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Forward for SimCLR+ stage (combined losses).
        
        Args:
            z1: Projections from view 1 [B, D]
            z2: Projections from view 2 [B, D]
        
        Returns:
            (total_loss, loss_dict)
        """
        loss_dict = {}
        total_loss = 0.0
        
        # NT-Xent loss
        ntxent = nt_xent_loss(z1, z2, temperature=self.temperature)
        total_loss = total_loss + self.weight_ntxent * ntxent
        loss_dict['ntxent'] = ntxent.item()
        
        # Truncated Triplet loss
        if self.use_triplet:
            triplet = self.triplet_loss(z1, z2)
            total_loss = total_loss + self.weight_triplet * triplet
            loss_dict['triplet'] = triplet.item()
        
        # Neural Clustering loss
        if self.use_clustering:
            cluster = self.clustering(z1, z2)
            total_loss = total_loss + self.weight_cluster * cluster
            loss_dict['cluster'] = cluster.item()
        
        loss_dict['total'] = total_loss.item()
        
        return total_loss, loss_dict
    
    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        p1: Optional[torch.Tensor] = None,
        p2: Optional[torch.Tensor] = None,
        mode: str = 'simclr'
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Unified forward pass.
        
        Args:
            z1, z2: Projections (for SimCLR mode) or targets (for BYOL mode)
            p1, p2: Predictions (only for BYOL mode)
            mode: 'byol' or 'simclr'
        
        Returns:
            (total_loss, loss_dict)
        """
        if mode == 'byol':
            if p1 is None or p2 is None:
                raise ValueError("BYOL mode requires predictions p1, p2")
            return self.byol_forward(p1, p2, z1, z2)
        else:
            return self.simclr_forward(z1, z2)
    
    def get_cluster_assignments(
        self, 
        embeddings: torch.Tensor
    ) -> torch.Tensor:
        """Get cluster assignments if clustering is enabled."""
        if self.use_clustering:
            hard_assignments, _ = self.clustering.get_cluster_assignments(embeddings)
            return hard_assignments
        return None


class StagedLossScheduler:
    """
    Scheduler for adjusting loss weights during training.
    
    Can be used to:
    - Gradually increase triplet/clustering weights
    - Decrease temperature over time
    - Warmup certain loss components
    """
    
    def __init__(
        self,
        combined_loss: CombinedLoss,
        warmup_epochs: int = 10,
        initial_triplet_weight: float = 0.01,
        initial_cluster_weight: float = 0.01
    ):
        self.loss_module = combined_loss
        self.warmup_epochs = warmup_epochs
        self.initial_triplet_weight = initial_triplet_weight
        self.initial_cluster_weight = initial_cluster_weight
        
        self.target_triplet_weight = combined_loss.weight_triplet
        self.target_cluster_weight = combined_loss.weight_cluster
    
    def step(self, epoch: int):
        """Update loss weights based on current epoch."""
        if epoch < self.warmup_epochs:
            progress = epoch / self.warmup_epochs
            
            # Linear warmup for triplet and clustering losses
            self.loss_module.weight_triplet = (
                self.initial_triplet_weight +
                progress * (self.target_triplet_weight - self.initial_triplet_weight)
            )
            self.loss_module.weight_cluster = (
                self.initial_cluster_weight +
                progress * (self.target_cluster_weight - self.initial_cluster_weight)
            )
        else:
            self.loss_module.weight_triplet = self.target_triplet_weight
            self.loss_module.weight_cluster = self.target_cluster_weight
    
    def get_current_weights(self) -> Dict[str, float]:
        """Get current loss weights."""
        return {
            'ntxent': self.loss_module.weight_ntxent,
            'triplet': self.loss_module.weight_triplet,
            'cluster': self.loss_module.weight_cluster
        }
