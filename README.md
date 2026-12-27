# 🌿 Leaf Doctor: Plant Disease Detection

Show it a photo of a leaf. It names the plant and the disease, says how sure it is, and marks the part of the photo it looked at. It knows 38 leaf conditions of 14 plants.

**🚀 Live app: [leaf-doctor-waseem.streamlit.app](https://leaf-doctor-waseem.streamlit.app)**

![Leaf Doctor home screen](images/app_home.png)

## What I found

A model trained on lab photos scored 99% on new lab photos, but only 20% on photos taken in real fields. After fine-tuning on field photos it reached 65% in the field and kept 98% in the lab.

| Test photos the model had never seen | Lab photos only | **After field photos** |
|---|---|---|
| Field photos, right answer (236) | 20.3% | **64.8%** |
| Field photos, right answer in top 3 | 42.8% | **92.0%** |
| Field photos, macro F1 | 0.177 | **0.643** |
| Lab photos, right answer (5,431) | 99.0% | **98.3%** |

236 field photos is a small test, so the real field accuracy is probably between 59% and 71%.

## Features

- Upload a photo, use the camera or try a sample
- Top 3 guesses with a confidence score
- **"Not sure"** message when the confidence is below 60%
- **Heatmap** that shows which part of the photo led to each guess
- Photos are only used to make the guess; the app does not save them

![Heatmap on a potato leaf](images/app_heatmap.png)

## How it works

1. **Split by leaf.** The lab dataset has several photos of the same leaf. With a random split, 75% of the test photos showed a leaf that was also in the training photos. Here every known leaf is in one split only, which avoids this data leakage.
2. **Transfer learning.** A ResNet18 that already knows everyday objects was trained on 43,443 lab photos.
3. **Field photos.** Training continued on a half-and-half mix of lab photos and 1,911 field photos, with strong zoom, rotation and colour changes. Near copies, including copies of test photos, were removed first.
4. **"Not sure" limit.** The 60% limit was chosen on validation photos. On the field test, the model was at least 60% sure for 138 of 236 photos and right on 83% of those. Below the limit it was right on only 39%.

### Does the heatmap tell the truth?

I hid one fifth of each photo and checked whether the model still gave the same answer (338 field validation photos):

| Hidden part | Average confidence | Same answer |
|---|---|---|
| Nothing | 69% | 100% |
| **Hottest part** | **31%** | **47%** |
| Random part | 52% | 71% |
| Coldest part | 71% | 93% |

Hiding the hottest part changes the answer most often, so the heatmap does show what the model relies on.

## Limitations

- 11 of the 38 conditions have no field photos, for example healthy potato and healthy corn. How well the model finds them in a real field is unknown.
- Similar diseases are often mixed up. In the field test it recognised only 2 of 9 tomato bacterial spot photos and 1 of 4 corn gray leaf spot photos.
- Some field labels are wrong: 10 near-identical photos appear in PlantDoc's training and test folders under different disease names.
- About 25% of the lab photos have no leaf ID, so a few photos of the same leaf may still be in two splits.
- It always picks one of the 38 conditions, even if the photo does not show a leaf.
- This is a student project. Ask a local agriculture expert before treating a plant.

## Project structure

```
app/          Streamlit website and sample photos
src/          Data splits, training, testing, prediction and heatmap
notebooks/    Data exploration, split by leaf, image checks
data/         Lists of photos in each split and the field test results
models/       The trained model used by the app
tests/        Unit tests (pytest)
images/       Screenshots and confusion matrix
```

## Run it locally

Python 3.12 is needed.

```
git clone https://github.com/Waseemraza56/plant-disease-detection.git
cd plant-disease-detection
python -m pip install -r requirements.txt
python -m streamlit run app/streamlit_app.py
```

## Train and test it again

First download the photos as described in [data/README.md](data/README.md). An NVIDIA GPU is strongly recommended; for one, install PyTorch with the command from [pytorch.org](https://pytorch.org/get-started/locally/) before the rest.

```
python -m pip install -r requirements-dev.txt
python -m src.train            # lab photos, saves models/leaf_model.pt
python -m src.train_field      # adds field photos, saves models/field_model.pt
python -m src.evaluate         # lab test and confusion matrix
python -m src.field_test       # field test
python -m src.heatmap_check    # heatmap table
python -m pytest               # unit tests, no photos needed
```

Training picks photos at random, so a new model can score a little higher or lower.

## Data credits

- **PlantVillage**: 54,305 lab photos, [Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset), CC BY-NC-SA 4.0. Hughes and Salathé, [An open access repository of images on plant health](https://arxiv.org/abs/1511.08060), 2015. The sample photos in the app come from this dataset.
- **PlantDoc**: field photos, [GitHub](https://github.com/pratikkayal/PlantDoc-Dataset), CC BY 4.0. Singh et al., [PlantDoc: A Dataset for Visual Plant Disease Detection](https://arxiv.org/abs/1911.10317), 2020.

PlantVillage does not allow commercial use, so this project is for learning only.

## Author

**Waseem Raza**, B.Tech CSE (AI/ML), IILM University
[GitHub](https://github.com/Waseemraza56) · [LinkedIn](https://www.linkedin.com/in/waseemraza56)
