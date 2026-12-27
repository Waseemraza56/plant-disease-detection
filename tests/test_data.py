import pandas as pd

from src.config import FIELD_SPLITS_FILE, SPLITS_FILE


def test_no_leaf_is_in_two_splits():
    df = pd.read_csv(SPLITS_FILE)
    assert df.groupby("leaf")["split"].nunique().max() == 1


def test_every_split_has_all_38_conditions():
    df = pd.read_csv(SPLITS_FILE)
    assert df.groupby("split")["label"].nunique().to_dict() == {"train": 38, "val": 38, "test": 38}


def test_field_photos_are_unique_and_use_known_labels():
    lab = pd.read_csv(SPLITS_FILE)
    field = pd.read_csv(FIELD_SPLITS_FILE)
    assert field["file"].is_unique
    assert set(field["label"]) <= set(lab["label"])
