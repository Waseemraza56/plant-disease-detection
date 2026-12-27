import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from src.config import BATCH_SIZE, IMAGE_DIR, IMAGE_SIZE, SPLITS_FILE

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

to_tensor = [
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
]

train_transform = v2.Compose([
    v2.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
    v2.RandomHorizontalFlip(),
    v2.RandomVerticalFlip(),
    v2.ColorJitter(brightness=0.2, contrast=0.2),
    *to_tensor,
])

eval_transform = v2.Compose([
    v2.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    *to_tensor,
])


class LeafDataset(Dataset):
    def __init__(self, split):
        df = pd.read_csv(SPLITS_FILE)
        self.classes = sorted(df["label"].unique())
        part = df[df["split"] == split]
        self.files = part["file"].tolist()
        self.labels = [self.classes.index(name) for name in part["label"]]
        self.transform = train_transform if split == "train" else eval_transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        image = Image.open(IMAGE_DIR / self.files[i]).convert("RGB")
        return self.transform(image), self.labels[i]


def make_loader(split, workers=4):
    return DataLoader(
        LeafDataset(split),
        batch_size=BATCH_SIZE,
        shuffle=(split == "train"),
        num_workers=workers,
        pin_memory=True,
        persistent_workers=workers > 0,
    )