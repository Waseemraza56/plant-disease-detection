import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image
from torch import nn

from src.dataset import eval_transform


@torch.no_grad()
def make_heat(model, image, class_id):
    body = nn.Sequential(*list(model.children())[:-2])
    weights = model.fc.weight[class_id]
    photo = eval_transform(image).unsqueeze(0).to(weights.device)
    maps = body(photo)[0]
    heat = (weights[:, None, None] * maps).sum(dim=0).relu()
    return (heat / (heat.max() + 1e-8)).cpu().numpy()


def paint_heat(image, heat, strength=0.65):
    small = Image.fromarray((heat * 255).astype("uint8"))
    heat = np.asarray(small.resize(image.size, Image.Resampling.BICUBIC)) / 255
    colors = colormaps["jet"](heat)[:, :, :3] * 255
    share = (heat * strength)[:, :, None]
    mixed = np.asarray(image) * (1 - share) + colors * share
    return Image.fromarray(mixed.astype("uint8"))
