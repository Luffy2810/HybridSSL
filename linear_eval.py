"""
Linear Evaluation Protocol

Standard protocol for evaluating SSL representations:
1. Freeze the encoder backbone
2. Train a linear classifier on top of frozen features
3. Evaluate on test set

This is the standard way to measure SSL representation quality.
"""

import os
import sys
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.model.backbone import HybridEncoder
from src.model.simclr import SimCLRModel
from src.model.byol import BYOLModel
from src.dataset.dataloader import get_linear_dataloader, get_test_dataloader


class LinearClassifier(nn.Module):
    """Simple linear classifier."""
    
    def __init__(self, feature_dim: int, num_classes: int):
        super(LinearClassifier, self).__init__()
        self.fc = nn.Linear(feature_dim, num_classes)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def load_encoder(checkpoint_path: str, model_type: str = 'simclr') -> HybridEncoder:
    """
    Load encoder from checkpoint.
    
    Args:
        checkpoint_path: Path to model checkpoint
        model_type: 'simclr' or 'byol'
    
    Returns:
        HybridEncoder with loaded weights
    """
    if model_type == 'simclr':
        model = SimCLRModel()
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict)
        encoder = model.encoder
    else:
        model = BYOLModel()
        state_dict = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(state_dict)
        encoder = model.online_encoder
    
    return encoder


def extract_features(
    encoder: HybridEncoder,
    dataloader: DataLoader,
    device: torch.device
) -> tuple:
    """
    Extract features from encoder for entire dataset.
    
    Args:
        encoder: Feature encoder
        dataloader: DataLoader
        device: Device
    
    Returns:
        Tuple of (features, labels)
    """
    encoder.eval()
    features_list = []
    labels_list = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting features"):
            images = batch['image'].to(device)
            labels = batch['label']
            
            # Extract backbone features (before projection)
            feats, _ = encoder(images, return_features=True)
            
            features_list.append(feats.cpu())
            labels_list.append(labels)
    
    features = torch.cat(features_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    
    return features, labels


def train_linear_classifier(
    train_features: torch.Tensor,
    train_labels: torch.Tensor,
    test_features: torch.Tensor,
    test_labels: torch.Tensor,
    num_classes: int,
    device: torch.device,
    epochs: int = 100,
    lr: float = 0.1,
    batch_size: int = 256
) -> dict:
    """
    Train and evaluate linear classifier.
    
    Args:
        train_features: Training features [N, D]
        train_labels: Training labels [N]
        test_features: Test features [M, D]
        test_labels: Test labels [M]
        num_classes: Number of classes
        device: Device
        epochs: Training epochs
        lr: Learning rate
        batch_size: Batch size
    
    Returns:
        Dictionary with evaluation results
    """
    feature_dim = train_features.shape[1]
    
    # Create classifier
    classifier = LinearClassifier(feature_dim, num_classes).to(device)
    
    # Create simple dataloaders from tensors
    train_dataset = torch.utils.data.TensorDataset(train_features, train_labels)
    test_dataset = torch.utils.data.TensorDataset(test_features, test_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Optimizer
    optimizer = optim.SGD(classifier.parameters(), lr=lr, momentum=0.9, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()
    
    # Training
    train_losses = []
    train_accs = []
    test_accs = []
    best_test_acc = 0
    
    for epoch in range(epochs):
        # Train
        classifier.train()
        epoch_loss = 0
        correct = 0
        total = 0
        
        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            outputs = classifier(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        scheduler.step()
        
        train_loss = epoch_loss / len(train_loader)
        train_acc = 100. * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Evaluate
        classifier.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for features, labels in test_loader:
                features = features.to(device)
                labels = labels.to(device)
                
                outputs = classifier(features)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        test_acc = 100. * correct / total
        test_accs.append(test_acc)
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs}: Train Loss={train_loss:.4f}, "
                  f"Train Acc={train_acc:.2f}%, Test Acc={test_acc:.2f}%")
    
    return {
        'best_test_acc': best_test_acc,
        'final_test_acc': test_accs[-1],
        'train_losses': train_losses,
        'train_accs': train_accs,
        'test_accs': test_accs,
        'classifier': classifier
    }


def linear_eval(
    model_path: str,
    model_type: str = 'simclr',
    dataset: str = 'imagenette',
    dataset_path: str = None,
    device: str = 'cuda',
    epochs: int = 100,
    lr: float = 0.1,
    batch_size: int = 256,
    results_dir: str = 'linear_eval_results'
):
    """
    Run linear evaluation.
    
    Args:
        model_path: Path to trained model checkpoint
        model_type: 'simclr' or 'byol'
        dataset: Dataset name
        dataset_path: Path to dataset
        device: Device
        epochs: Training epochs
        lr: Learning rate
        batch_size: Batch size
        results_dir: Directory to save results
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    os.makedirs(results_dir, exist_ok=True)
    
    # Load encoder
    print(f"\nLoading encoder from {model_path}...")
    encoder = load_encoder(model_path, model_type)
    encoder = encoder.to(device)
    encoder.eval()
    
    # Get dataloaders
    print("\nLoading datasets...")
    train_loader, num_classes = get_linear_dataloader(
        dataset_name=dataset,
        dataset_path=dataset_path,
        batch_size=batch_size
    )
    test_loader, _ = get_test_dataloader(
        dataset_name=dataset,
        dataset_path=dataset_path,
        batch_size=batch_size
    )
    
    print(f"Number of classes: {num_classes}")
    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")
    
    # Extract features
    print("\nExtracting training features...")
    train_features, train_labels = extract_features(encoder, train_loader, device)
    
    print("Extracting test features...")
    test_features, test_labels = extract_features(encoder, test_loader, device)
    
    print(f"Feature dimension: {train_features.shape[1]}")
    
    # Train linear classifier
    print("\nTraining linear classifier...")
    results = train_linear_classifier(
        train_features, train_labels,
        test_features, test_labels,
        num_classes, device,
        epochs=epochs, lr=lr, batch_size=batch_size
    )
    
    # Report results
    print("\n" + "="*60)
    print("Linear Evaluation Results")
    print("="*60)
    print(f"Best Test Accuracy: {results['best_test_acc']:.2f}%")
    print(f"Final Test Accuracy: {results['final_test_acc']:.2f}%")
    print("="*60)
    
    # Plot results
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    axes[0].plot(results['train_losses'])
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    
    # Accuracy plot
    axes[1].plot(results['train_accs'], label='Train')
    axes[1].plot(results['test_accs'], label='Test')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy (%)')
    axes[1].set_title('Accuracy')
    axes[1].legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, 'linear_eval_results.png'))
    plt.close()
    
    # Save results
    np.savez(
        os.path.join(results_dir, 'linear_eval_data.npz'),
        train_losses=results['train_losses'],
        train_accs=results['train_accs'],
        test_accs=results['test_accs']
    )
    
    torch.save(
        results['classifier'].state_dict(),
        os.path.join(results_dir, 'linear_classifier.pth')
    )
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Linear Evaluation")
    parser.add_argument("--model-path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--model-type", type=str, default="simclr", choices=["simclr", "byol"])
    parser.add_argument("--dataset", type=str, default="imagenette")
    parser.add_argument("--dataset-path", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--results-dir", type=str, default="linear_eval_results")
    
    args = parser.parse_args()
    
    linear_eval(
        model_path=args.model_path,
        model_type=args.model_type,
        dataset=args.dataset,
        dataset_path=args.dataset_path,
        device=args.device,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        results_dir=args.results_dir
    )
