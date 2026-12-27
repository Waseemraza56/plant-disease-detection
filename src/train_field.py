import time

import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from src.config import (BATCH_SIZE, FIELD_MODEL_FILE, FIELD_SPLITS_FILE, FIELD_TRAIN_DIR,
                        IMAGE_DIR, IMAGE_SIZE, SPLITS_FILE)
from src.dataset import eval_transform, to_tensor
from src.model import load_model
from src.train import DEVICE, evaluate, train_one_epoch

FIELD_EPOCHS = 12
PHOTOS_PER_EPOCH = 8000

strong_transform = v2.Compose([
    v2.RandomResizedCrop(IMAGE_SIZE, scale=(0.3, 1.0)),
    v2.RandomHorizontalFlip(),
    v2.RandomVerticalFlip(),
    v2.RandomRotation(30),
    v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
    *to_tensor,
])


class PhotoList(Dataset):
    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert("RGB")
        return self.transform(image), self.labels[i]


def read_split(csv_file, folder, split, classes):
    df = pd.read_csv(csv_file)
    part = df[df["split"] == split]
    paths = [folder / name for name in part["file"]]
    labels = [classes.index(name) for name in part["label"]]
    return paths, labels


def make_train_loader(classes):
    lab_paths, lab_labels = read_split(SPLITS_FILE, IMAGE_DIR, "train", classes)
    field_paths, field_labels = read_split(FIELD_SPLITS_FILE, FIELD_TRAIN_DIR, "train", classes)
    print(f"Lab photos: {len(lab_paths)}  Field photos: {len(field_paths)}")

    data = PhotoList(lab_paths + field_paths, lab_labels + field_labels, strong_transform)
    chances = [0.5 / len(lab_paths)] * len(lab_paths) + [0.5 / len(field_paths)] * len(field_paths)
    sampler = WeightedRandomSampler(chances, num_samples=PHOTOS_PER_EPOCH)
    return DataLoader(data, batch_size=BATCH_SIZE, sampler=sampler, num_workers=4,
                      pin_memory=True, persistent_workers=True)


def make_val_loader(csv_file, folder, classes):
    paths, labels = read_split(csv_file, folder, "val", classes)
    return DataLoader(PhotoList(paths, labels, eval_transform), batch_size=BATCH_SIZE,
                      num_workers=2, persistent_workers=True)


def main():
    model, classes = load_model(DEVICE)
    train_loader = make_train_loader(classes)
    field_val = make_val_loader(FIELD_SPLITS_FILE, FIELD_TRAIN_DIR, classes)

    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=FIELD_EPOCHS)

    best, _ = evaluate(model, field_val)
    print(f"Before training: field val accuracy {best:.3f}")
    for epoch in range(1, FIELD_EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        scheduler.step()
        accuracy, _ = evaluate(model, field_val)
        print(f"Epoch {epoch}: loss {loss:.3f}  field val accuracy {accuracy:.3f}  ({time.time() - start:.0f} s)")
        if accuracy > best:
            best = accuracy
            torch.save({"model": model.state_dict(), "classes": classes}, FIELD_MODEL_FILE)
            print("  saved")


if __name__ == "__main__":
    main()
    