"""
Data Augmentation Pipelines for SSL

Strong augmentations following SimCLR and BYOL best practices:
- Random resized crop
- Random horizontal flip
- Color jitter (brightness, contrast, saturation, hue)
- Random grayscale
- Gaussian blur
"""

import random
from typing import Tuple, List

import torch
from torchvision import transforms as T
from PIL import Image, ImageFilter


class GaussianBlur:
    """
    Gaussian blur augmentation with random sigma.
    """
    
    def __init__(self, sigma: Tuple[float, float] = (0.1, 2.0)):
        self.sigma = sigma
    
    def __call__(self, x: Image.Image) -> Image.Image:
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
        return x


class Solarization:
    """
    Solarization augmentation (invert pixels above threshold).
    Used in BYOL and improves representation quality.
    """
    
    def __init__(self, threshold: int = 128):
        self.threshold = threshold
    
    def __call__(self, x: Image.Image) -> Image.Image:
        from PIL import ImageOps
        return ImageOps.solarize(x, self.threshold)


def get_ssl_transforms(
    img_size: int = 224,
    color_strength: float = 1.0,
    blur_prob: float = 0.5,
    solarize_prob: float = 0.0,
    normalize: bool = True
) -> T.Compose:
    """
    Get strong augmentation pipeline for SSL training.
    
    Args:
        img_size: Output image size
        color_strength: Strength of color jitter (1.0 = standard SimCLR)
        blur_prob: Probability of applying Gaussian blur
        solarize_prob: Probability of applying solarization
        normalize: Whether to normalize to ImageNet stats
    
    Returns:
        Composed transform pipeline
    """
    # Color jitter with adjustable strength
    color_jitter = T.ColorJitter(
        brightness=0.8 * color_strength,
        contrast=0.8 * color_strength,
        saturation=0.8 * color_strength,
        hue=0.2 * color_strength
    )
    
    transforms = [
        T.RandomResizedCrop(img_size, scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomApply([color_jitter], p=0.8),
        T.RandomGrayscale(p=0.2),
    ]
    
    # Gaussian blur
    if blur_prob > 0:
        transforms.append(T.RandomApply([GaussianBlur()], p=blur_prob))
    
    # Solarization (used in BYOL v2)
    if solarize_prob > 0:
        transforms.append(T.RandomApply([Solarization()], p=solarize_prob))
    
    # To tensor and normalize
    transforms.append(T.ToTensor())
    
    if normalize:
        transforms.append(
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        )
    
    return T.Compose(transforms)


def get_eval_transforms(
    img_size: int = 224,
    normalize: bool = True
) -> T.Compose:
    """
    Get evaluation/inference transforms (no augmentation).
    
    Args:
        img_size: Output image size
        normalize: Whether to normalize to ImageNet stats
    
    Returns:
        Composed transform pipeline
    """
    transforms = [
        T.Resize(int(img_size * 256 / 224)),
        T.CenterCrop(img_size),
        T.ToTensor(),
    ]
    
    if normalize:
        transforms.append(
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        )
    
    return T.Compose(transforms)


class TwoCropTransform:
    """
    Transform that returns two randomly augmented versions of an image.
    """
    
    def __init__(self, transform: T.Compose):
        self.transform = transform
    
    def __call__(self, x: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.transform(x), self.transform(x)


class AsymmetricTwoCropTransform:
    """
    Asymmetric augmentation (different transforms for each view).
    
    View 1: Stronger augmentation
    View 2: Weaker augmentation (BYOL-style)
    """
    
    def __init__(
        self,
        transform1: T.Compose,
        transform2: T.Compose
    ):
        self.transform1 = transform1
        self.transform2 = transform2
    
    def __call__(self, x: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.transform1(x), self.transform2(x)


def get_byol_transforms(img_size: int = 224) -> AsymmetricTwoCropTransform:
    """
    Get BYOL-style asymmetric transforms.
    
    View 1: Standard strong augmentation
    View 2: Strong augmentation + solarization
    """
    transform1 = get_ssl_transforms(
        img_size=img_size,
        blur_prob=1.0,  # Always blur
        solarize_prob=0.0
    )
    
    transform2 = get_ssl_transforms(
        img_size=img_size,
        blur_prob=0.1,  # Less blur
        solarize_prob=0.2  # Add solarization
    )
    
    return AsymmetricTwoCropTransform(transform1, transform2)


def get_simclr_transforms(img_size: int = 224) -> TwoCropTransform:
    """
    Get SimCLR-style symmetric transforms.
    """
    transform = get_ssl_transforms(
        img_size=img_size,
        blur_prob=0.5,
        solarize_prob=0.0
    )
    
    return TwoCropTransform(transform)
