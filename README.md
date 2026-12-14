# ResNet from Scratch — CIFAR-10

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Harris-Waheed/resnet-cifar10/blob/main/resnet_cifar10.ipynb)

A clean, from-scratch PyTorch implementation of a residual network (ResNet) for CIFAR-10 image classification. Every layer is written explicitly — no `torchvision.models` — with a training loop that includes validation, early stopping and best-checkpoint saving.

## Overview

- **Custom residual blocks** with identity shortcuts and 1×1 projection shortcuts when the shape changes.
- **Four-stage architecture** at 32×32 resolution, doubling channels and halving spatial size at each stage.
- **80/20 train–validation split** with a seeded, reproducible split.
- **Early stopping** (patience 3) that restores the best validation checkpoint.
- **Colab-ready**: runs end-to-end on a free T4 GPU.

## Model architecture

| Component | Detail |
| --- | --- |
| Stem | 3×3 conv, 64 filters → BatchNorm → ReLU |
| Stage 1 | 2 residual blocks, 64 channels, stride 1 |
| Stage 2 | 2 residual blocks, 128 channels, stride 2 |
| Stage 3 | 2 residual blocks, 256 channels, stride 2 |
| Stage 4 | 2 residual blocks, 512 channels, stride 2 |
| Pooling | Global average pooling (AdaptiveAvgPool2d(1)) |
| Head | Linear 512→256 → ReLU → Linear 256→128 → ReLU → Linear 128→10 |

Each `ResBlock` applies two 3×3 convolutions, each followed by batch normalization. The shortcut is an identity connection when input and output shapes match, otherwise a 1×1 convolution with batch normalization. The block adds the shortcut to the residual branch before the final ReLU.

## Training setup

| Setting | Value |
| --- | --- |
| Dataset | CIFAR-10 (50,000 train / 10,000 test) |
| Input normalization | mean = std = 0.5 per channel |
| Optimizer | Adam, learning rate 1e-3 |
| Loss | Cross-entropy |
| Batch size | 64 (train) / 32 (validation, test) |
| Max epochs | 20 |
| Early stopping | Patience 3 on validation loss |
| Split seed | 42 |

## Results

The notebook was run on a Colab T4 GPU. Training stopped early after epoch 6:

| Epoch | Train loss | Train acc | Val loss | Val acc |
| --- | --- | --- | --- | --- |
| 1 | 0.5749 | 80.18% | 0.6566 | 78.22% |
| 2 | 0.3550 | 87.44% | 0.6457 | 80.12% |
| 3 | 0.2569 | 90.95% | **0.6212** | **81.23%** |
| 4 | 0.1785 | 93.82% | 0.7445 | 80.34% |
| 5 | 0.1372 | 95.23% | 0.7674 | 80.75% |
| 6 | 0.1093 | 96.18% | 0.8110 | 80.08% |

Best validation accuracy: **81.23%** (epoch 3), restored from `best_model.pth` after early stopping.

Validation loss rises while training accuracy climbs past 96%, which is the expected overfitting gap for an unaugmented CIFAR-10 run. The test split is not evaluated in this saved run.

## Repository structure

```
resnet-cifar10/
├── resnet_cifar10.ipynb   # Full implementation: data, model, training, evaluation
├── requirements.txt       # Python dependencies
├── LICENSE                # MIT
└── README.md
```

## Getting started

### Google Colab (recommended)

1. Open `resnet_cifar10.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Select **Runtime → Run all**.

The CIFAR-10 archive downloads automatically to `./data` on first run.

### Local environment

```bash
git clone https://github.com/Harris-Waheed/resnet-cifar10.git
cd resnet-cifar10

python -m venv .venv
source .venv/bin/activate     # Windows: .venv\Scripts\activate

pip install -r requirements.txt
jupyter notebook resnet_cifar10.ipynb
```

## Improving the result

The current run is a baseline. The largest expected gains, in order:

- **Data augmentation** — `RandomCrop(32, padding=4)` and `RandomHorizontalFlip` typically add several accuracy points.
- **Learning-rate schedule** — cosine annealing or `ReduceLROnPlateau` with a longer schedule.
- **Test-set evaluation** — report final accuracy on the held-out 10,000 images.
- **Regularization** — label smoothing, dropout before the classifier, or weight decay.

## License

Released under the [MIT License](LICENSE).
