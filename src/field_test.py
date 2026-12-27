import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score

from src.config import FIELD_DIR, FIELD_MODEL_FILE, MODEL_FILE, PROJECT_DIR
from src.dataset import eval_transform
from src.model import load_model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

FIELD_CLASSES = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}


@torch.no_grad()
def check_photo(model, classes, path):
    image = Image.open(path).convert("RGB")
    batch = eval_transform(image).unsqueeze(0).to(DEVICE)
    share = model(batch).softmax(dim=1)[0]
    top = share.topk(3)
    return [classes[i] for i in top.indices.tolist()], top.values[0].item()


def check_model(name, model_file):
    model, classes = load_model(DEVICE, model_file)
    rows = []
    for folder, real in FIELD_CLASSES.items():
        for path in sorted((FIELD_DIR / folder).iterdir()):
            guesses, sure = check_photo(model, classes, path)
            rows.append({
                "photo": f"{folder}/{path.name}",
                "real": real,
                "guess": guesses[0],
                "sure": sure,
                "right": guesses[0] == real,
                "in_top3": real in guesses,
            })

    df = pd.DataFrame(rows)
    f1 = f1_score(df["real"], df["guess"], labels=sorted(df["real"].unique()), average="macro")
    print(f"\n{name}: {len(df)} field photos")
    print(f"  Accuracy: {df['right'].mean():.4f}")
    print(f"  Macro F1: {f1:.4f}")
    print(f"  Real answer in top 3: {df['in_top3'].mean():.4f}")
    print(f"  How sure when wrong: {df.loc[~df['right'], 'sure'].mean():.4f}")
    return df


def main():
    check_model("Old model", MODEL_FILE)
    df = check_model("New model", FIELD_MODEL_FILE)

    print("\nNew model, right answers per class:")
    print(df.groupby("real")["right"].agg(["sum", "count"]).sort_values("sum").to_string())
    print("\nNew model, most common mistakes:")
    print(df[~df["right"]].groupby(["real", "guess"]).size().sort_values(ascending=False).head(8).to_string())

    df.to_csv(PROJECT_DIR / "data" / "field_results.csv", index=False)


if __name__ == "__main__":
    main()