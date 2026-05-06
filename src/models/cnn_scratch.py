"""From-scratch CNN: 4 Conv-BN-ReLU-MaxPool blocks + GAP + dropout + FC."""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ScratchCNN(nn.Module):
    """Compact CNN sized for ~224x224 inputs and 38 plant-disease classes."""

    def __init__(self, num_classes: int = 38, dropout: float = 0.3, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(in_channels, 32),   # 224 -> 112
            ConvBlock(32, 64),             # 112 -> 56
            ConvBlock(64, 128),            # 56  -> 28
            ConvBlock(128, 256),           # 28  -> 14
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def build_model(num_classes: int = 38, dropout: float = 0.3) -> ScratchCNN:
    return ScratchCNN(num_classes=num_classes, dropout=dropout)
