import torch
from PIL import ImageOps

from src.config import FIELD_MODEL_FILE
from src.dataset import eval_transform
from src.heatmap import make_heat, paint_heat
from src.model import load_model

SURE_LIMIT = 0.6


def nice_name(label):
    plant, disease = label.split("___")
    plant = plant.replace("Pepper,_bell", "Bell pepper").split("_(")[0]
    return plant, disease.replace("_", " ").strip()


class LeafDoctor:
    def __init__(self):
        self.model, self.classes = load_model("cpu", FIELD_MODEL_FILE)

    @torch.no_grad()
    def predict(self, image, top=3):
        image = ImageOps.exif_transpose(image).convert("RGB")
        batch = eval_transform(image).unsqueeze(0)
        shares = self.model(batch).softmax(dim=1)[0]
        best = shares.topk(top)

        guesses = []
        for share, i in zip(best.values.tolist(), best.indices.tolist()):
            plant, disease = nice_name(self.classes[i])
            guesses.append({"plant": plant, "disease": disease, "share": share, "class_id": i})
        return guesses

    def heatmap(self, image, class_id):
        image = ImageOps.exif_transpose(image).convert("RGB")
        heat = make_heat(self.model, image, class_id)
        image.thumbnail((800, 800))
        return paint_heat(image, heat)
