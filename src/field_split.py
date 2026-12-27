import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.config import FIELD_DIR, FIELD_SPLITS_FILE, FIELD_TRAIN_DIR
from src.field_test import FIELD_CLASSES


def fingerprint(path):
    small = Image.open(path).convert("L").resize((17, 16))
    pixels = np.asarray(small).astype(int)
    return (pixels[:, 1:] > pixels[:, :-1]).ravel()


def main():
    test_photos = sorted(FIELD_DIR.glob("*/*"))
    seen = [fingerprint(path) for path in test_photos]
    names = [f"TEST {path.parent.name}" for path in test_photos]

    rows, copies = [], 0
    for folder, label in FIELD_CLASSES.items():
        for path in sorted((FIELD_TRAIN_DIR / folder).iterdir()):
            mark = fingerprint(path)
            differences = (np.array(seen) != mark).sum(axis=1)
            closest = differences.argmin()
            if differences[closest] <= 16:
                copies += 1
                print(f"copy: {folder}/{path.name}  =  {names[closest]}")
                continue
            seen.append(mark)
            names.append(f"TRAIN {folder}")
            rows.append({"file": f"{folder}/{path.name}", "label": label})

    df = pd.DataFrame(rows)
    train, val = train_test_split(df, test_size=0.15, stratify=df["label"], random_state=42)
    df["split"] = "train"
    df.loc[val.index, "split"] = "val"
    df.to_csv(FIELD_SPLITS_FILE, index=False)

    print("\nCopies removed:", copies)
    print(df["split"].value_counts().to_string())


if __name__ == "__main__":
    main()