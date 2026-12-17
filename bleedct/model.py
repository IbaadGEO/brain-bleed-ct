import torch.nn as nn
import torchvision


def build_model(pretrained: bool = True) -> nn.Module:
    """ResNet-50 with six yes/no outputs: any bleed plus the five subtypes."""
    model = torchvision.models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 6)
    return model
