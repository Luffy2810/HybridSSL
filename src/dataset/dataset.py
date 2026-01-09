"""
SSL Dataset

Unified dataset class for self-supervised learning that supports:
- ImageNette
- TinyImageNet
- Custom image folders
"""

import os
from typing import Dict, Tuple, Optional, Callable, Any
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image


class SSLDataset(Dataset):
    """
    Self-supervised learning dataset.
    
    Returns two augmented views of the same image for contrastive/BYOL training.
    Optionally returns labels for debugging/evaluation purposes.
    """
    
    def __init__(
        self,
        root_dir: str,
        file_list: list = None,
        transform: Callable = None,
        return_labels: bool = False,
        label_list: list = None,
        label_to_idx: dict = None
    ):
        """
        Args:
            root_dir: Root directory containing images
            file_list: List of file paths (relative or absolute)
            transform: Transform to apply (should return two views)
            return_labels: Whether to return labels
            label_list: List of labels (same length as file_list)
            label_to_idx: Mapping from label strings to indices
        """
        self.root_dir = root_dir
        self.transform = transform
        self.return_labels = return_labels
        
        if file_list is not None:
            self.file_names = file_list
        else:
            # Auto-discover images
            self.file_names = self._discover_images(root_dir)
        
        self.labels = label_list
        self.label_to_idx = label_to_idx
    
    def _discover_images(self, root_dir: str) -> list:
        """Discover all images in directory (recursively)."""
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
        images = []
        
        for root, dirs, files in os.walk(root_dir):
            for file in files:
                if Path(file).suffix.lower() in extensions:
                    images.append(os.path.join(root, file))
        
        return sorted(images)
    
    def _load_image(self, path: str) -> Image.Image:
        """Load image and convert to RGB."""
        if not os.path.isabs(path):
            path = os.path.join(self.root_dir, path)
        
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')
    
    def __len__(self) -> int:
        return len(self.file_names)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get item at index.
        
        Returns:
            Dict with keys:
            - 'image1': First augmented view
            - 'image2': Second augmented view
            - 'label': (optional) Label index
            - 'path': Image file path
        """
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        img_path = self.file_names[idx]
        image = self._load_image(img_path)
        
        if self.transform is not None:
            image1, image2 = self.transform(image)
        else:
            # Default: just convert to tensor
            from torchvision import transforms as T
            to_tensor = T.ToTensor()
            image1 = to_tensor(image)
            image2 = to_tensor(image)
        
        sample = {
            'image1': image1,
            'image2': image2,
            'path': img_path
        }
        
        if self.return_labels and self.labels is not None:
            label = self.labels[idx]
            if self.label_to_idx is not None:
                label = self.label_to_idx.get(label, 0)
            sample['label'] = label
        
        return sample


class EvalDataset(Dataset):
    """
    Dataset for linear evaluation (single image, with labels).
    """
    
    def __init__(
        self,
        root_dir: str,
        file_list: list = None,
        label_list: list = None,
        label_to_idx: dict = None,
        transform: Callable = None
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.label_to_idx = label_to_idx
        
        if file_list is not None:
            self.file_names = file_list
            self.labels = label_list
        else:
            # Auto-discover with labels from folder structure
            self.file_names, self.labels, self.label_to_idx = self._discover_with_labels(root_dir)
    
    def _discover_with_labels(self, root_dir: str) -> Tuple[list, list, dict]:
        """Discover images with labels from folder structure."""
        extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.webp'}
        images = []
        labels = []
        
        # Assume folder structure: root_dir/class_name/image.jpg
        for class_name in sorted(os.listdir(root_dir)):
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            
            for file in os.listdir(class_dir):
                if Path(file).suffix.lower() in extensions:
                    images.append(os.path.join(class_dir, file))
                    labels.append(class_name)
        
        # Create label mapping
        unique_labels = sorted(set(labels))
        label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        
        return images, labels, label_to_idx
    
    def _load_image(self, path: str) -> Image.Image:
        with open(path, 'rb') as f:
            img = Image.open(f)
            return img.convert('RGB')
    
    def __len__(self) -> int:
        return len(self.file_names)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        img_path = self.file_names[idx]
        image = self._load_image(img_path)
        
        if self.transform is not None:
            image = self.transform(image)
        else:
            from torchvision import transforms as T
            image = T.ToTensor()(image)
        
        label = self.labels[idx]
        if self.label_to_idx is not None:
            label = self.label_to_idx[label]
        
        return {
            'image': image,
            'label': label,
            'path': img_path
        }
    
    def get_num_classes(self) -> int:
        """Get number of classes."""
        return len(self.label_to_idx)
