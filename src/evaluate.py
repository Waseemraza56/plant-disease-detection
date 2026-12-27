import matplotlib.pyplot as plt
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.config import FIELD_MODEL_FILE, IMAGES_DIR
from src.dataset import make_loader
from src.model import load_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def predict(model, loader):
    predictions, truth = [], []
    for images, labels in loader:
        scores = model(images.to(DEVICE))
        predictions += scores.argmax(dim=1).tolist()
        truth += labels.tolist()
    return truth, predictions


def show_mistakes(matrix, classes, top=10):
    rows = []
    for i, real in enumerate(classes):
        for j, guess in enumerate(classes):
            if i != j and matrix[i, j] > 0:
                rows.append({"real": real, "guess": guess, "photos": matrix[i, j]})
    table = pd.DataFrame(rows, columns=["real", "guess", "photos"])
    print(table.sort_values("photos", ascending=False).head(top).to_string(index=False))


def save_matrix(matrix, classes):
    share = matrix / matrix.sum(axis=1, keepdims=True)
    plt.figure(figsize=(16, 14))
    plt.imshow(share, cmap="Greens")
    plt.colorbar(label="share of real class")
    plt.xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    plt.yticks(range(len(classes)), classes, fontsize=7)
    plt.xlabel("Model's guess")
    plt.ylabel("Real disease")
    plt.tight_layout()
    IMAGES_DIR.mkdir(exist_ok=True)
    plt.savefig(IMAGES_DIR / "confusion_matrix.png", dpi=150)


def main(split="test"):
    model, classes = load_model(DEVICE, FIELD_MODEL_FILE)
    truth, predictions = predict(model, make_loader(split, workers=2))

    print(f"{split} photos: {len(truth)}")
    print(f"Accuracy: {accuracy_score(truth, predictions):.4f}")
    print(f"Macro F1: {f1_score(truth, predictions, average='macro'):.4f}")

    report = classification_report(truth, predictions, target_names=classes, output_dict=True)
    scores = pd.DataFrame(report).T.loc[classes].sort_values("f1-score")
    print("\nWeakest classes:")
    print(scores.head(8).round(3).to_string())

    matrix = confusion_matrix(truth, predictions)
    print("\nMost common mistakes:")
    show_mistakes(matrix, classes)
    save_matrix(matrix, classes)


if __name__ == "__main__":
    main()