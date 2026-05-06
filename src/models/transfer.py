"""ResNet18 transfer learning: pretrained backbone + new classifier head."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


def build_model(
    num_classes: int = 38,
    pretrained: bool = True,
    freeze_backbone: bool = True,
    dropout: float = 0.2,
) -> nn.Module:
    """ResNet18 with the FC head replaced for ``num_classes`` outputs.

    When ``freeze_backbone=True`` only the new head is trainable. Unfreeze later
    by calling :func:`unfreeze_backbone` for fine-tuning.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(in_features, num_classes),
    )
    return model


def unfreeze_backbone(model: nn.Module, from_layer: str = "layer3") -> None:
    """Unfreeze parameters from the named layer onward for fine-tuning."""
    unfreeze = False
    for name, param in model.named_parameters():
        if name.startswith(from_layer):
            unfreeze = True
        if unfreeze:
            param.requires_grad = True


def trainable_parameters(model: nn.Module) -> list[torch.nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]
