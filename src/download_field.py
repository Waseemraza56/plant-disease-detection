import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from urllib.request import urlopen

from src.config import FIELD_DIR

REPO = "pratikkayal/PlantDoc-Dataset"
LIST_URL = f"https://api.github.com/repos/{REPO}/git/trees/master?recursive=1"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/master/"


def save_photo(item):
    number, path = item
    folder = path.split("/")[1]
    target = FIELD_DIR / folder / f"{number:03d}.jpg"
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(RAW_URL + quote(path), timeout=60) as response:
        target.write_bytes(response.read())


def main():
    with urlopen(LIST_URL, timeout=60) as response:
        files = json.load(response)["tree"]
    photos = sorted(f["path"] for f in files if f["type"] == "blob" and f["path"].startswith("test/"))
    print("Photos to download:", len(photos))

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(save_photo, enumerate(photos, start=1)))
    print("Saved:", len(list(FIELD_DIR.glob("*/*.jpg"))))


if __name__ == "__main__":
    main()