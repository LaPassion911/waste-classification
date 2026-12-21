"""Model factory: the six pretrained timm models and the two from-scratch baselines."""
from __future__ import annotations

import timm
import torch
from torch import nn


# ------------------------------------------------------------------------- pretrained models

def build_pretrained(cfg: dict, key: str, pretrained: bool = True) -> nn.Module:
    """Load ImageNet weights and replace the classifier with a new 10-class layer.

    timm's ``num_classes=`` argument replaces the architecture-specific classifier
    (``fc`` for ResNet, ``classifier`` for DenseNet/MobileNet/EfficientNet, ``head.fc`` for
    ConvNeXt and VGG), so we never assume every model has ``model.fc``.
    """
    m = cfg["models"][key]
    name = f"{m['timm_name']}.{m['pretrained_tag']}"
    return timm.create_model(
        name, pretrained=pretrained,
        num_classes=cfg["project"]["num_classes"],
        drop_rate=cfg["training"]["drop_rate"],
    )


def classifier_params(model: nn.Module) -> list[nn.Parameter]:
    return list(model.get_classifier().parameters())


def freeze_backbone(model: nn.Module) -> None:
    """Stage 1 (feature extraction): only the new classifier is trainable."""
    for p in model.parameters():
        p.requires_grad = False
    for p in classifier_params(model):
        p.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    """Stage 2 (fine-tuning): every layer is trainable."""
    for p in model.parameters():
        p.requires_grad = True


def set_train_mode(model: nn.Module, frozen_backbone: bool) -> None:
    """model.train(), but keep BatchNorm statistics fixed while the backbone is frozen."""
    model.train()
    if frozen_backbone:
        for mod in model.modules():
            if isinstance(mod, nn.modules.batchnorm._BatchNorm):
                mod.eval()


def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


def target_layer(model: nn.Module, name: str) -> nn.Module:
    """The layer Grad-CAM reads (last convolutional feature map before global pooling)."""
    return model.get_submodule(name)

# ----------------------------------------------------------------------------------- baselines

class MLP(nn.Module):
    """Baseline 1: a fully connected network on the flattened 64x64x3 image."""

    def __init__(self, in_size: int, hidden: list[int], dropout: float, num_classes: int):
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        prev = 3 * in_size * in_size
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class CustomCNN(nn.Module):
    """Baseline 2: four Conv-BN-ReLU x2 + MaxPool blocks, global average pooling, dropout, linear."""

    def __init__(self, channels: list[int], dropout: float, num_classes: int):
        super().__init__()
        blocks, prev = [], 3
        for c in channels:
            blocks.append(nn.Sequential(
                nn.Conv2d(prev, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
            prev = c
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(prev, num_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


BASELINE_GRADCAM_LAYER = {"custom_cnn": "features.3"}


def build_baseline(cfg: dict, key: str) -> nn.Module:
    b, k = cfg["baselines"][key], cfg["project"]["num_classes"]
    if key == "mlp":
        return MLP(cfg["data"]["mlp_image_size"], b["hidden"], b["dropout"], k)
    if key == "custom_cnn":
        return CustomCNN(b["channels"], b["dropout"], k)
    raise KeyError(key)


def load_weights(model: nn.Module, path) -> nn.Module:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model
