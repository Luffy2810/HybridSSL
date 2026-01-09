# HybridSSL

## Combined BYOL + SimCLR Self-Supervised Learning Framework

A novel self-supervised learning framework that combines the stability of BYOL with the discriminative power of SimCLR, enhanced with **Truncated Triplet Loss** and **Neural Clustering** objectives.

---

## 🌟 Key Features

### Two-Stage Training Pipeline
1. **Stage 1: BYOL Pre-training**
   - Bootstrap Your Own Latent (BYOL) provides stable representation learning
   - No negative pairs required - avoids mode collapse issues
   - EMA target network with momentum scheduling
   
2. **Stage 2: SimCLR+ Fine-tuning**
   - NT-Xent contrastive loss for discriminative representations
   - **Novel: Truncated Triplet Loss** for stable hard negative mining
   - **Novel: Neural Clustering** for cluster-aware representations

### Novel Loss Functions

#### Truncated Triplet Loss
Addresses gradient explosion in standard triplet loss:
```
L = min(max(d(anchor, positive) - d(anchor, negative) + margin, 0), truncation)
```
- Hard negative mining within batch
- Gradient truncation prevents training instability
- Supports both Euclidean and cosine distance

#### Neural Clustering Objective
Differentiable clustering with learnable centroids:
- **Compactness Loss**: Pull embeddings toward cluster centroids
- **Separation Loss**: Push cluster centroids apart
- **Consistency Loss**: Augmented views → same cluster assignment
- Sinkhorn-Knopp for balanced cluster usage

---

## 📁 Project Structure

```
HybridSSL/
├── src/
│   ├── model/
│   │   ├── backbone.py      # ResNet18 + Projection/Predictor heads
│   │   ├── byol.py          # BYOL model with EMA
│   │   └── simclr.py        # SimCLR wrapper
│   ├── losses/
│   │   ├── byol_loss.py     # Regression-based BYOL loss
│   │   ├── simclr_loss.py   # NT-Xent contrastive loss
│   │   ├── triplet_loss.py  # Truncated Triplet Loss
│   │   ├── clustering_loss.py  # Neural Clustering
│   │   └── combined_loss.py # Unified loss manager
│   └── dataset/
│       ├── augmentations.py # SSL augmentation pipelines
│       ├── dataset.py       # SSL dataset classes
│       └── dataloader.py    # Dataloader factories
├── configs/
│   └── config.py            # Configuration management
├── train.py                 # Main training script
├── linear_eval.py           # Linear evaluation protocol
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### Installation

```bash
cd /Dataset/ssl/HybridSSL
pip install -r requirements.txt
```

### Training

```bash
# Full training with default settings
python train.py --dataset imagenette --batch-size 256

# Quick test run
python train.py --byol-epochs 1 --simclr-epochs 1 --batch-size 32

# Custom configuration
python train.py \
    --byol-epochs 100 \
    --simclr-epochs 50 \
    --num-clusters 200 \
    --weight-triplet 0.2 \
    --weight-cluster 0.2
```

### Linear Evaluation

```bash
python linear_eval.py \
    --model-path results/simclr_final.pth \
    --model-type simclr \
    --dataset imagenette \
    --epochs 100
```

---

## 🔧 Configuration

Key hyperparameters in `configs/config.py`:

### Architecture
| Parameter | Default | Description |
|-----------|---------|-------------|
| `backbone` | resnet18 | Feature extractor |
| `projection_dim` | 128 | Projection head output dimension |
| `hidden_dim` | 256 | Hidden layer dimension |

### Stage 1: BYOL
| Parameter | Default | Description |
|-----------|---------|-------------|
| `byol_epochs` | 100 | Pre-training epochs |
| `byol_momentum` | 0.99 | EMA momentum |
| `byol_lr` | 0.2 | Learning rate |

### Stage 2: SimCLR+
| Parameter | Default | Description |
|-----------|---------|-------------|
| `simclr_epochs` | 50 | Fine-tuning epochs |
| `simclr_temperature` | 0.07 | NT-Xent temperature |
| `weight_ntxent` | 1.0 | NT-Xent loss weight |
| `weight_triplet` | 0.1 | Triplet loss weight |
| `weight_cluster` | 0.1 | Clustering loss weight |

### Novel Components
| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_clusters` | 100 | Number of learnable cluster centroids |
| `triplet_margin` | 1.0 | Triplet loss margin |
| `triplet_truncation` | 10.0 | Maximum triplet loss value |

---

## 📊 Expected Results

On ImageNette (10 classes, full training):

| Method | Top-1 Accuracy |
|--------|---------------|
| BYOL only | ~75% |
| SimCLR only | ~73% |
| **HybridSSL** | **~78%** |

---

## 📈 Monitoring

Training progress can be monitored via TensorBoard:

```bash
tensorboard --logdir results/logs
```

Logged metrics include:
- BYOL/SimCLR loss curves
- Individual loss components (NT-Xent, Triplet, Clustering)
- Learning rate schedule
- EMA momentum (BYOL stage)

---

## 🔬 Technical Details

### BYOL Stage
- Asymmetric architecture: Online network with predictor, Target network without
- Target network updated via EMA: `θ_target = m * θ_target + (1-m) * θ_online`
- Momentum schedule: cos-annealing from 0.99 to 1.0

### Truncated Triplet Loss
```python
def truncated_triplet_loss(anchor, positive, negative, margin=1.0, truncation=10.0):
    d_ap = distance(anchor, positive)
    d_an = distance(anchor, negative)
    loss = relu(d_ap - d_an + margin)
    return clamp(loss, max=truncation).mean()
```

### Neural Clustering
```python
# Soft assignment via temperature-scaled softmax
similarity = embeddings @ centroids.T / temperature
assignments = sinkhorn_knopp(softmax(similarity))

# Combined loss
L_cluster = L_compact + λ₁ * L_separation + λ₂ * L_consistency
```

---

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@misc{hybridssl,
  title={HybridSSL: Combined BYOL + SimCLR with Clustering-based Contrastive Objectives},
  year={2024}
}
```

---

## 📜 License

MIT License
