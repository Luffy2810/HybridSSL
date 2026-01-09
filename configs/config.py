"""
HybridSSL Configuration

Centralized configuration for all hyperparameters.
Supports command-line argument parsing and YAML loading.
"""

from dataclasses import dataclass, field
from typing import Optional
import argparse


@dataclass
class HybridSSLConfig:
    """Configuration for HybridSSL training."""
    
    # ============== Architecture ==============
    backbone: str = "resnet18"
    projection_dim: int = 128
    hidden_dim: int = 256
    predictor_hidden_dim: int = 256
    pretrained_backbone: bool = False
    
    # ============== Stage 1: BYOL ==============
    byol_epochs: int = 100
    byol_momentum: float = 0.99
    byol_momentum_schedule: bool = True  # Increase momentum over training
    byol_lr: float = 0.2
    byol_weight_decay: float = 1.5e-6
    byol_optimizer: str = "sgd"  # 'sgd' or 'adam'
    
    # ============== Stage 2: SimCLR+ ==============
    simclr_epochs: int = 50
    simclr_temperature: float = 0.07
    simclr_lr: float = 0.001
    simclr_weight_decay: float = 1e-4
    simclr_optimizer: str = "adam"
    
    # ============== Loss Weights (SimCLR+ Stage) ==============
    weight_ntxent: float = 1.0
    weight_triplet: float = 0.1
    weight_cluster: float = 0.1
    use_triplet: bool = True
    use_clustering: bool = True
    
    # ============== Triplet Loss ==============
    triplet_margin: float = 1.0
    triplet_truncation: float = 10.0
    triplet_distance: str = "cosine"  # 'cosine' or 'euclidean'
    
    # ============== Neural Clustering ==============
    num_clusters: int = 100
    cluster_temperature: float = 0.1
    use_sinkhorn: bool = True
    sinkhorn_iterations: int = 3
    
    # ============== Data ==============
    dataset: str = "imagenette"  # 'imagenette', 'tinyimagenet', or custom path
    dataset_path: Optional[str] = None
    batch_size: int = 256
    img_size: int = 224
    num_workers: int = 8
    
    # ============== Training ==============
    device: str = "cuda"
    seed: int = 42
    log_interval: int = 10
    save_interval: int = 10
    results_dir: str = "results"
    
    # ============== Learning Rate Schedule ==============
    lr_scheduler: str = "cosine"  # 'cosine' or 'step'
    warmup_epochs: int = 10
    
    # ============== Resume Training ==============
    resume: bool = True
    resume_path: Optional[str] = None
    
    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {k: v for k, v in self.__dict__.items()}
    
    @classmethod
    def from_dict(cls, d: dict) -> "HybridSSLConfig":
        """Create config from dictionary."""
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def parse_args() -> HybridSSLConfig:
    """Parse command-line arguments into config."""
    parser = argparse.ArgumentParser(
        description="HybridSSL: Combined BYOL + SimCLR Training"
    )
    
    # Architecture
    parser.add_argument("--backbone", type=str, default="resnet18")
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    
    # BYOL Stage
    parser.add_argument("--byol-epochs", type=int, default=100)
    parser.add_argument("--byol-momentum", type=float, default=0.99)
    parser.add_argument("--byol-lr", type=float, default=0.2)
    
    # SimCLR Stage
    parser.add_argument("--simclr-epochs", type=int, default=50)
    parser.add_argument("--simclr-temperature", type=float, default=0.07)
    parser.add_argument("--simclr-lr", type=float, default=0.001)
    
    # Loss weights
    parser.add_argument("--weight-ntxent", type=float, default=1.0)
    parser.add_argument("--weight-triplet", type=float, default=0.1)
    parser.add_argument("--weight-cluster", type=float, default=0.1)
    parser.add_argument("--no-triplet", action="store_true")
    parser.add_argument("--no-clustering", action="store_true")
    
    # Clustering
    parser.add_argument("--num-clusters", type=int, default=100)
    parser.add_argument("--cluster-temperature", type=float, default=0.1)
    
    # Triplet
    parser.add_argument("--triplet-margin", type=float, default=1.0)
    parser.add_argument("--triplet-truncation", type=float, default=10.0)
    
    # Data
    parser.add_argument("--dataset", type=str, default="imagenette")
    parser.add_argument("--dataset-path", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--num-workers", type=int, default=8)
    
    # Training
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--no-resume", action="store_true")
    
    args = parser.parse_args()
    
    # Create config from args
    config = HybridSSLConfig(
        backbone=args.backbone,
        projection_dim=args.projection_dim,
        hidden_dim=args.hidden_dim,
        byol_epochs=args.byol_epochs,
        byol_momentum=args.byol_momentum,
        byol_lr=args.byol_lr,
        simclr_epochs=args.simclr_epochs,
        simclr_temperature=args.simclr_temperature,
        simclr_lr=args.simclr_lr,
        weight_ntxent=args.weight_ntxent,
        weight_triplet=args.weight_triplet,
        weight_cluster=args.weight_cluster,
        use_triplet=not args.no_triplet,
        use_clustering=not args.no_clustering,
        num_clusters=args.num_clusters,
        cluster_temperature=args.cluster_temperature,
        triplet_margin=args.triplet_margin,
        triplet_truncation=args.triplet_truncation,
        dataset=args.dataset,
        dataset_path=args.dataset_path,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
        device=args.device,
        seed=args.seed,
        results_dir=args.results_dir,
        resume=not args.no_resume,
    )
    
    return config


# Default configuration instance
default_config = HybridSSLConfig()
