"""
HybridSSL Training Script

Two-stage training pipeline:
1. BYOL pre-training: Stable representation learning without negative pairs
2. SimCLR+ fine-tuning: Contrastive refinement with clustering objectives

Usage:
    python train.py --byol-epochs 100 --simclr-epochs 50 --batch-size 256
"""

import os
import sys
import random
import numpy as np
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import HybridSSLConfig, parse_args
from src.model.byol import BYOLModel, byol_loss_symmetric
from src.model.simclr import SimCLRModel
from src.losses.combined_loss import CombinedLoss, StagedLossScheduler
from src.dataset.dataloader import get_ssl_dataloader


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_momentum_schedule(epoch: int, total_epochs: int, base_momentum: float = 0.99) -> float:
    """
    Cosine momentum schedule: momentum increases from base to 1.0.
    This makes the target network more stable as training progresses.
    """
    return 1 - (1 - base_momentum) * (np.cos(np.pi * epoch / total_epochs) + 1) / 2


def save_checkpoint(
    path: str,
    epoch: int,
    model: nn.Module,
    optimizer: optim.Optimizer,
    losses: list,
    stage: str,
    **kwargs
):
    """Save training checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'losses': losses,
        'stage': stage,
        **kwargs
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: str, model: nn.Module, optimizer: optim.Optimizer = None):
    """Load training checkpoint."""
    checkpoint = torch.load(path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


def plot_losses(losses: list, save_path: str, title: str = "Training Losses"):
    """Plot and save loss curve."""
    plt.figure(figsize=(10, 6))
    sns.set_style('darkgrid')
    plt.plot(losses)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(title)
    plt.savefig(save_path)
    plt.close()


def train_byol_stage(
    config: HybridSSLConfig,
    dataloader,
    device: torch.device,
    writer: SummaryWriter,
    results_dir: str
) -> BYOLModel:
    """
    Stage 1: BYOL Pre-training
    
    Train using BYOL's self-supervised approach:
    - Online network predicts target network representations
    - Target network updated via EMA
    - No negative pairs required
    """
    print("\n" + "="*60)
    print("STAGE 1: BYOL Pre-training")
    print("="*60 + "\n")
    
    # Create model
    model = BYOLModel(
        projection_dim=config.projection_dim,
        hidden_dim=config.hidden_dim,
        predictor_hidden_dim=config.predictor_hidden_dim,
        momentum=config.byol_momentum,
        pretrained=config.pretrained_backbone
    ).to(device)
    
    # Optimizer
    if config.byol_optimizer == 'sgd':
        optimizer = optim.SGD(
            list(model.online_encoder.parameters()) + list(model.predictor.parameters()),
            lr=config.byol_lr,
            weight_decay=config.byol_weight_decay,
            momentum=0.9
        )
    else:
        optimizer = optim.Adam(
            list(model.online_encoder.parameters()) + list(model.predictor.parameters()),
            lr=config.byol_lr,
            weight_decay=config.byol_weight_decay
        )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=config.byol_epochs * len(dataloader),
        eta_min=0
    )
    
    # Resume if checkpoint exists
    losses = []
    start_epoch = 0
    checkpoint_path = os.path.join(results_dir, 'byol_checkpoint.pth')
    
    if config.resume and os.path.isfile(checkpoint_path):
        print(f"Resuming BYOL training from {checkpoint_path}")
        checkpoint = load_checkpoint(checkpoint_path, model, optimizer)
        start_epoch = checkpoint['epoch'] + 1
        losses = checkpoint['losses']
        print(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    model.train()
    
    for epoch in range(start_epoch, config.byol_epochs):
        epoch_losses = []
        
        # Update momentum schedule
        if config.byol_momentum_schedule:
            momentum = get_momentum_schedule(epoch, config.byol_epochs, config.byol_momentum)
        else:
            momentum = config.byol_momentum
        
        pbar = tqdm(dataloader, desc=f"BYOL Epoch {epoch+1}/{config.byol_epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            optimizer.zero_grad()
            
            # Get augmented views
            x1 = batch['image1'].to(device)
            x2 = batch['image2'].to(device)
            
            # Forward pass
            p1, p2, z1, z2 = model(x1, x2)
            
            # Compute BYOL loss (symmetric)
            loss = byol_loss_symmetric(p1, p2, z1, z2)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            # Update target network with EMA
            model.update_target_network(momentum=momentum)
            
            # Logging
            epoch_losses.append(loss.item())
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'mom': f'{momentum:.4f}',
                'lr': f'{scheduler.get_last_lr()[0]:.6f}'
            })
        
        # Epoch summary
        avg_loss = np.mean(epoch_losses)
        losses.append(avg_loss)
        
        writer.add_scalar('BYOL/loss', avg_loss, epoch)
        writer.add_scalar('BYOL/momentum', momentum, epoch)
        writer.add_scalar('BYOL/lr', scheduler.get_last_lr()[0], epoch)
        
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % config.save_interval == 0 or epoch == config.byol_epochs - 1:
            save_checkpoint(
                checkpoint_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                losses=losses,
                stage='byol'
            )
            plot_losses(losses, os.path.join(results_dir, 'byol_losses.png'), 'BYOL Training Loss')
    
    print("\nBYOL pre-training complete!")
    
    # Save final BYOL model
    torch.save(model.state_dict(), os.path.join(results_dir, 'byol_final.pth'))
    
    return model


def train_simclr_stage(
    config: HybridSSLConfig,
    byol_model: BYOLModel,
    dataloader,
    device: torch.device,
    writer: SummaryWriter,
    results_dir: str
) -> SimCLRModel:
    """
    Stage 2: SimCLR+ Fine-tuning
    
    Fine-tune using contrastive learning with additional objectives:
    - NT-Xent contrastive loss
    - Truncated triplet loss
    - Neural clustering objective
    """
    print("\n" + "="*60)
    print("STAGE 2: SimCLR+ Fine-tuning")
    print("="*60 + "\n")
    
    # Create SimCLR model from BYOL's online encoder
    model = SimCLRModel.from_byol(byol_model, use_target=False)
    model = model.to(device)
    
    # Combined loss module
    loss_fn = CombinedLoss(
        temperature=config.simclr_temperature,
        weight_ntxent=config.weight_ntxent,
        triplet_margin=config.triplet_margin,
        triplet_truncation=config.triplet_truncation,
        weight_triplet=config.weight_triplet,
        num_clusters=config.num_clusters,
        embedding_dim=config.projection_dim,
        cluster_temperature=config.cluster_temperature,
        weight_cluster=config.weight_cluster,
        use_triplet=config.use_triplet,
        use_clustering=config.use_clustering
    ).to(device)
    
    # Loss scheduler for warmup
    loss_scheduler = StagedLossScheduler(
        loss_fn,
        warmup_epochs=config.warmup_epochs,
        initial_triplet_weight=0.01,
        initial_cluster_weight=0.01
    )
    
    # Optimizer includes clustering centroids
    params = list(model.parameters())
    if config.use_clustering:
        params += list(loss_fn.clustering.parameters())
    
    if config.simclr_optimizer == 'adam':
        optimizer = optim.Adam(params, lr=config.simclr_lr, weight_decay=config.simclr_weight_decay)
    else:
        optimizer = optim.SGD(params, lr=config.simclr_lr, weight_decay=config.simclr_weight_decay, momentum=0.9)
    
    # Scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.simclr_epochs * len(dataloader),
        eta_min=0
    )
    
    # Resume if checkpoint exists
    losses = []
    start_epoch = 0
    checkpoint_path = os.path.join(results_dir, 'simclr_checkpoint.pth')
    
    if config.resume and os.path.isfile(checkpoint_path):
        print(f"Resuming SimCLR training from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'loss_fn_state_dict' in checkpoint:
            loss_fn.load_state_dict(checkpoint['loss_fn_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        losses = checkpoint['losses']
        print(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    model.train()
    loss_fn.train()
    
    for epoch in range(start_epoch, config.simclr_epochs):
        epoch_losses = []
        loss_components = {'ntxent': [], 'triplet': [], 'cluster': []}
        
        # Update loss weights
        loss_scheduler.step(epoch)
        current_weights = loss_scheduler.get_current_weights()
        
        pbar = tqdm(dataloader, desc=f"SimCLR Epoch {epoch+1}/{config.simclr_epochs}")
        
        for batch_idx, batch in enumerate(pbar):
            optimizer.zero_grad()
            
            # Get augmented views
            x1 = batch['image1'].to(device)
            x2 = batch['image2'].to(device)
            
            # Forward pass
            z1, z2 = model(x1, x2)
            
            # Compute combined loss
            loss, loss_dict = loss_fn.simclr_forward(z1, z2)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            # Logging
            epoch_losses.append(loss.item())
            for key in loss_components:
                if key in loss_dict:
                    loss_components[key].append(loss_dict[key])
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'ntxent': f'{loss_dict.get("ntxent", 0):.4f}',
                'lr': f'{scheduler.get_last_lr()[0]:.6f}'
            })
        
        # Epoch summary
        avg_loss = np.mean(epoch_losses)
        losses.append(avg_loss)
        
        writer.add_scalar('SimCLR/total_loss', avg_loss, epoch)
        for key, values in loss_components.items():
            if values:
                writer.add_scalar(f'SimCLR/{key}_loss', np.mean(values), epoch)
        writer.add_scalar('SimCLR/lr', scheduler.get_last_lr()[0], epoch)
        
        for key, val in current_weights.items():
            writer.add_scalar(f'SimCLR/weight_{key}', val, epoch)
        
        print(f"Epoch {epoch+1}: Loss = {avg_loss:.4f}")
        
        # Save checkpoint
        if (epoch + 1) % config.save_interval == 0 or epoch == config.simclr_epochs - 1:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss_fn_state_dict': loss_fn.state_dict(),
                'losses': losses,
                'stage': 'simclr'
            }, checkpoint_path)
            plot_losses(losses, os.path.join(results_dir, 'simclr_losses.png'), 'SimCLR+ Training Loss')
    
    print("\nSimCLR+ fine-tuning complete!")
    
    # Save final model
    torch.save(model.state_dict(), os.path.join(results_dir, 'simclr_final.pth'))
    torch.save(loss_fn.state_dict(), os.path.join(results_dir, 'loss_fn_final.pth'))
    
    return model


def train(config: HybridSSLConfig):
    """
    Main training function.
    
    Runs two-stage training:
    1. BYOL pre-training
    2. SimCLR+ fine-tuning
    """
    # Setup
    set_seed(config.seed)
    
    device = torch.device(config.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create results directory
    results_dir = config.results_dir
    os.makedirs(results_dir, exist_ok=True)
    
    # TensorBoard writer
    log_dir = os.path.join(results_dir, 'logs', datetime.now().strftime('%Y%m%d_%H%M%S'))
    writer = SummaryWriter(log_dir=log_dir)
    
    # Log config
    print("\n" + "="*60)
    print("HybridSSL Configuration")
    print("="*60)
    for key, value in config.to_dict().items():
        print(f"  {key}: {value}")
    print("="*60 + "\n")
    
    # Create dataloader
    print("Loading dataset...")
    dataloader = get_ssl_dataloader(
        dataset_name=config.dataset,
        dataset_path=config.dataset_path,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        img_size=config.img_size,
        transform_type='byol'  # Use asymmetric transforms
    )
    print(f"Dataset size: {len(dataloader.dataset)} samples")
    print(f"Batches per epoch: {len(dataloader)}")
    
    # ==================== STAGE 1: BYOL ====================
    byol_model = train_byol_stage(
        config=config,
        dataloader=dataloader,
        device=device,
        writer=writer,
        results_dir=results_dir
    )
    
    # ==================== STAGE 2: SimCLR+ ====================
    simclr_model = train_simclr_stage(
        config=config,
        byol_model=byol_model,
        dataloader=dataloader,
        device=device,
        writer=writer,
        results_dir=results_dir
    )
    
    # Cleanup
    writer.close()
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Models saved to: {results_dir}")
    print("  - byol_final.pth")
    print("  - simclr_final.pth")
    print("  - loss_fn_final.pth (includes learned cluster centroids)")
    
    return simclr_model


if __name__ == "__main__":
    config = parse_args()
    train(config)
