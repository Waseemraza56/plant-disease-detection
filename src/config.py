from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = Path.home() / "datasets"

SPLITS_FILE = PROJECT_DIR / "data" / "splits.csv"
IMAGE_DIR = DATASETS_DIR / "plantvillage" / "plantvillage dataset" / "color"

IMAGE_SIZE = 224
BATCH_SIZE = 64

MODEL_FILE = PROJECT_DIR / "models" / "leaf_model.pt"
EPOCHS = 5
LEARNING_RATE = 1e-4
IMAGES_DIR = PROJECT_DIR / "images"

FIELD_DIR = DATASETS_DIR / "plantdoc_test"
FIELD_TRAIN_DIR = DATASETS_DIR / "plantdoc_train" / "PlantDoc-Dataset" / "train"
FIELD_SPLITS_FILE = PROJECT_DIR / "data" / "field_splits.csv"
FIELD_MODEL_FILE = PROJECT_DIR / "models" / "field_model.pt"
