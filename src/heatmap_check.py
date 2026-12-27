import pandas as pd
import torch
from PIL import Image

from src.config import FIELD_SPLITS_FILE, FIELD_TRAIN_DIR, IMAGE_SIZE
from src.dataset import eval_transform
from src.heatmap import make_heat
from src.predict import LeafDoctor
from src.train import DEVICE
from src.train_field import read_split

GRID = 7
HIDDEN_SQUARES = 10


def hide(photo, squares):
    size = IMAGE_SIZE // GRID
    photo = photo.clone()
    for square in squares:
        row, column = divmod(int(square), GRID)
        photo[:, row * size:(row + 1) * size, column * size:(column + 1) * size] = 0
    return photo


@torch.no_grad()
def main():
    torch.manual_seed(42)
    doctor = LeafDoctor()
    model = doctor.model.to(DEVICE)
    paths, _ = read_split(FIELD_SPLITS_FILE, FIELD_TRAIN_DIR, "val", doctor.classes)

    rows = []
    for path in paths:
        image = Image.open(path).convert("RGB")
        photo = eval_transform(image).to(DEVICE)
        guess = model(photo.unsqueeze(0)).argmax().item()
        heat = torch.from_numpy(make_heat(model, image, guess)).flatten()
        order = heat.argsort(descending=True)

        hidden = {
            "nothing": [],
            "hottest part": order[:HIDDEN_SQUARES],
            "random part": torch.randperm(GRID * GRID)[:HIDDEN_SQUARES],
            "coldest part": order[-HIDDEN_SQUARES:],
        }
        batch = torch.stack([hide(photo, squares) for squares in hidden.values()])
        for name, share in zip(hidden, model(batch).softmax(dim=1)):
            rows.append({
                "hidden": name,
                "confidence": share[guess].item(),
                "same guess": share.argmax().item() == guess,
            })

    table = pd.DataFrame(rows).groupby("hidden", sort=False).mean()
    print(f"{len(paths)} field photos, {HIDDEN_SQUARES} of {GRID * GRID} squares hidden")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
