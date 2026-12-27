import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from src.config import MODEL_FILE


def build_model(num_classes, pretrained=True):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_model(device="cpu", path=MODEL_FILE):
    saved = torch.load(path, map_location=device)
    model = build_model(len(saved["classes"]), pretrained=False)
    model.load_state_dict(saved["model"])
    return model.to(device).eval(), saved["classes"]