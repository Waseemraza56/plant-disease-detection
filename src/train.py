import time

import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn

from src.config import EPOCHS, LEARNING_RATE, MODEL_FILE
from src.dataset import make_loader
from src.model import build_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def class_weights(labels, num_classes):
    counts = torch.bincount(torch.tensor(labels), minlength=num_classes)
    return len(labels) / (num_classes * counts)


def train_one_epoch(model, loader, loss_fn, optimizer):
    model.train()
    total_loss = 0
    for step, (images, labels) in enumerate(loader, start=1):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        with torch.autocast(DEVICE, dtype=torch.bfloat16):
            loss = loss_fn(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if step % 100 == 0:
            print(f"  batch {step}/{len(loader)}  loss {total_loss / step:.3f}")
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    predictions, truth = [], []
    for images, labels in loader:
        scores = model(images.to(DEVICE))
        predictions += scores.argmax(dim=1).tolist()
        truth += labels.tolist()
    return accuracy_score(truth, predictions), f1_score(truth, predictions, average="macro")


def main():
    print("Device:", DEVICE)
    train_loader = make_loader("train")
    val_loader = make_loader("val", workers=2)
    classes = train_loader.dataset.classes

    model = build_model(len(classes)).to(DEVICE)
    weights = class_weights(train_loader.dataset.labels, len(classes)).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    MODEL_FILE.parent.mkdir(exist_ok=True)
    best_f1 = 0
    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer)
        accuracy, f1 = evaluate(model, val_loader)
        minutes = (time.time() - start) / 60
        print(f"Epoch {epoch}: loss {loss:.3f}  val accuracy {accuracy:.3f}  val F1 {f1:.3f}  ({minutes:.1f} min)")
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"model": model.state_dict(), "classes": classes}, MODEL_FILE)
            print("  saved")


if __name__ == "__main__":
    main()