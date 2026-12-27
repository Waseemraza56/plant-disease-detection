import shutil

import pandas as pd

from src.config import IMAGE_DIR, PROJECT_DIR, SPLITS_FILE

SAMPLES_DIR = PROJECT_DIR / "app" / "samples"
SAMPLES = {
    "Apple": "Apple___Cedar_apple_rust",
    "Corn": "Corn_(maize)___Common_rust_",
    "Potato": "Potato___Early_blight",
    "Strawberry": "Strawberry___healthy",
}


def main():
    df = pd.read_csv(SPLITS_FILE)
    test = df[df["split"] == "test"]
    SAMPLES_DIR.mkdir(exist_ok=True)
    for name, label in SAMPLES.items():
        first = test[test["label"] == label]["file"].iloc[0]
        shutil.copy(IMAGE_DIR / first, SAMPLES_DIR / f"{name}.jpg")
        print("Saved", name)


if __name__ == "__main__":
    main()