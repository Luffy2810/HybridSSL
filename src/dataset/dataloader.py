"""
Dataloader Factory Functions

Functions to create dataloaders for:
- SSL training (two augmented views)
- Linear evaluation (single view with labels)
- Testing
"""

import os
import glob
import random
from typing import Optional, Tuple

from torch.utils.data import DataLoader

from .dataset import SSLDataset, EvalDataset
from .augmentations import (
    get_ssl_transforms,
    get_eval_transforms,
    TwoCropTransform,
    get_byol_transforms,
    get_simclr_transforms
)


# Default dataset paths (can be overridden)
IMAGENETTE_PATH = '../imagenette2'
TINYIMAGENET_PATH = './data/content'


def convert_labels_to_tokens(labels: list) -> dict:
    """Convert list of labels to token mapping."""
    unique_labels = sorted(set(labels))
    return {label: idx for idx, label in enumerate(unique_labels)}


def get_ssl_dataloader(
    dataset_name: str = 'imagenette',
    dataset_path: Optional[str] = None,
    batch_size: int = 256,
    num_workers: int = 8,
    img_size: int = 224,
    transform_type: str = 'simclr',
    shuffle: bool = True,
    pin_memory: bool = True,
    drop_last: bool = True
) -> DataLoader:
    """
    Get dataloader for SSL training.
    
    Args:
        dataset_name: 'imagenette' or 'tinyimagenet'
        dataset_path: Path to dataset (overrides default)
        batch_size: Batch size
        num_workers: Number of dataloader workers
        img_size: Image size for augmentation
        transform_type: 'simclr' (symmetric) or 'byol' (asymmetric)
        shuffle: Whether to shuffle
        pin_memory: Pin memory for faster GPU transfer
        drop_last: Drop last incomplete batch
    
    Returns:
        DataLoader for SSL training
    """
    # Get transforms
    if transform_type == 'byol':
        transform = get_byol_transforms(img_size)
    else:
        transform = get_simclr_transforms(img_size)
    
    # Get file list based on dataset
    if dataset_name == 'imagenette':
        root = dataset_path or IMAGENETTE_PATH
        file_list = sorted(glob.glob(f'{root}/train/*/*.JPEG', recursive=True))
        labels = [f.split('/')[-2] for f in file_list]
        
    elif dataset_name == 'tinyimagenet':
        root = dataset_path or TINYIMAGENET_PATH
        train_dir = os.path.join(root, 'Compiled_train')
        file_list = sorted(os.listdir(train_dir))
        file_list = [os.path.join(train_dir, f) for f in file_list]
        labels = [os.path.basename(f).split('_')[0] for f in file_list]
        
    else:
        # Custom path - auto-discover
        root = dataset_path
        file_list = None
        labels = None
    
    # Shuffle file list
    if shuffle and file_list is not None:
        combined = list(zip(file_list, labels)) if labels else [(f, None) for f in file_list]
        random.shuffle(combined)
        file_list = [x[0] for x in combined]
        labels = [x[1] for x in combined] if labels else None
    
    # Create dataset
    label_to_idx = convert_labels_to_tokens(labels) if labels else None
    
    dataset = SSLDataset(
        root_dir=root if file_list is None else '',
        file_list=file_list,
        transform=transform,
        return_labels=True,
        label_list=labels,
        label_to_idx=label_to_idx
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last
    )
    
    return dataloader


def get_linear_dataloader(
    dataset_name: str = 'imagenette',
    dataset_path: Optional[str] = None,
    batch_size: int = 256,
    num_workers: int = 4,
    img_size: int = 224,
    subset_fraction: float = 1.0,
    pin_memory: bool = True
) -> Tuple[DataLoader, int]:
    """
    Get dataloader for linear evaluation training.
    
    Args:
        dataset_name: 'imagenette' or 'tinyimagenet'
        dataset_path: Path to dataset
        batch_size: Batch size
        num_workers: Number of workers
        img_size: Image size
        subset_fraction: Fraction of dataset to use (1.0 = all)
        pin_memory: Pin memory
    
    Returns:
        Tuple of (DataLoader, num_classes)
    """
    transform = get_eval_transforms(img_size)
    
    if dataset_name == 'imagenette':
        root = dataset_path or IMAGENETTE_PATH
        train_dir = os.path.join(root, 'train')
    elif dataset_name == 'tinyimagenet':
        root = dataset_path or TINYIMAGENET_PATH
        train_dir = os.path.join(root, 'Compiled_train')
    else:
        train_dir = dataset_path
    
    dataset = EvalDataset(
        root_dir=train_dir,
        transform=transform
    )
    
    # Subset if needed
    if subset_fraction < 1.0:
        num_samples = int(len(dataset) * subset_fraction)
        indices = random.sample(range(len(dataset)), num_samples)
        dataset = torch.utils.data.Subset(dataset, indices)
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    num_classes = dataset.get_num_classes() if hasattr(dataset, 'get_num_classes') else 10
    
    return dataloader, num_classes


def get_test_dataloader(
    dataset_name: str = 'imagenette',
    dataset_path: Optional[str] = None,
    batch_size: int = 256,
    num_workers: int = 4,
    img_size: int = 224,
    pin_memory: bool = True
) -> Tuple[DataLoader, int]:
    """
    Get dataloader for testing/evaluation.
    
    Args:
        dataset_name: 'imagenette' or 'tinyimagenet'
        dataset_path: Path to dataset
        batch_size: Batch size
        num_workers: Number of workers
        img_size: Image size
        pin_memory: Pin memory
    
    Returns:
        Tuple of (DataLoader, num_classes)
    """
    transform = get_eval_transforms(img_size)
    
    if dataset_name == 'imagenette':
        root = dataset_path or IMAGENETTE_PATH
        val_dir = os.path.join(root, 'val')
    elif dataset_name == 'tinyimagenet':
        root = dataset_path or TINYIMAGENET_PATH
        val_dir = os.path.join(root, 'Compiled_val')
    else:
        val_dir = dataset_path
    
    dataset = EvalDataset(
        root_dir=val_dir,
        transform=transform
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    num_classes = dataset.get_num_classes() if hasattr(dataset, 'get_num_classes') else 10
    
    return dataloader, num_classes
