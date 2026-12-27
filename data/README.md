# Data

The photos are not in this repository because they are too large. These lists are:

| File | What it holds |
|---|---|
| `splits.csv` | 54,305 lab photos: file, label, leaf and split (train, val or test) |
| `field_splits.csv` | 2,249 field photos used for training (1,911) and validation (338) |
| `field_results.csv` | The final model's guess for each of the 236 field test photos |

## Get the photos

Put everything in a folder named `datasets` in your home folder, or change `DATASETS_DIR` in `src/config.py`.

1. **Lab photos** (about 2 GB): download [PlantVillage](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset) and unzip it into `datasets/plantvillage`. Only the `plantvillage dataset/color` folder is used.
2. **Leaf IDs** (2.4 MB): save [leaf-map.json](https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/master/leaf-map.json) in `datasets/plantvillage`. Only notebook 02 needs it.
3. **Field training photos** (about 0.9 GB): download [PlantDoc](https://www.kaggle.com/datasets/abdulhasibuddin/plant-doc-dataset) and unzip it into `datasets/plantdoc_train`.
4. **Field test photos** (about 75 MB): run `python -m src.download_field`.

`splits.csv` was made by notebook 02 and `field_splits.csv` by `python -m src.field_split`.
