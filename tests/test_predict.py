import numpy as np
import pytest
from PIL import Image

from src.config import PROJECT_DIR
from src.dataset import eval_transform
from src.heatmap import make_heat
from src.predict import nice_name

SAMPLES = PROJECT_DIR / "app" / "samples"


def test_nice_name():
    assert nice_name("Pepper,_bell___Bacterial_spot") == ("Bell pepper", "Bacterial spot")
    assert nice_name("Corn_(maize)___Common_rust_") == ("Corn", "Common rust")


@pytest.mark.parametrize("name, disease", [
    ("Apple", "Cedar apple rust"),
    ("Corn", "Common rust"),
    ("Potato", "Early blight"),
    ("Strawberry", "healthy"),
])
def test_samples_get_the_right_answer(doctor, name, disease):
    best = doctor.predict(Image.open(SAMPLES / f"{name}.jpg"))[0]
    assert (best["plant"], best["disease"]) == (name, disease)


def test_guesses_are_sorted_shares(doctor):
    shares = [guess["share"] for guess in doctor.predict(Image.open(SAMPLES / "Apple.jpg"))]
    assert len(shares) == 3
    assert shares == sorted(shares, reverse=True)
    assert 0 < sum(shares) <= 1


@pytest.mark.parametrize("mode", ["RGBA", "L", "P"])
def test_other_photo_types_work(doctor, mode):
    image = Image.open(SAMPLES / "Corn.jpg").convert(mode)
    assert len(doctor.predict(image)) == 3


def test_sideways_phone_photo_is_turned_upright(doctor):
    upright = Image.open(SAMPLES / "Potato.jpg")
    sideways = upright.transpose(Image.Transpose.ROTATE_90)
    sideways.getexif()[274] = 6
    assert doctor.predict(sideways) == doctor.predict(upright)


def test_heatmap_keeps_the_shape_but_shrinks_big_photos(doctor):
    small = Image.new("RGB", (300, 200), "green")
    big = Image.new("RGB", (4000, 3000), "green")
    assert doctor.heatmap(small, 0).size == (300, 200)
    assert doctor.heatmap(big, 0).size == (800, 600)


def grad_cam(model, photo, class_id):
    kept = {}

    def keep(layer, inputs, output):
        output.retain_grad()
        kept["maps"] = output

    hook = model.layer4.register_forward_hook(keep)
    model(photo.unsqueeze(0))[0, class_id].backward()
    hook.remove()
    model.zero_grad()

    maps = kept["maps"]
    weights = maps.grad.mean(dim=(2, 3), keepdim=True)
    heat = (weights * maps).sum(dim=1)[0].relu()
    return (heat / heat.max()).detach().numpy()


def test_heat_is_the_same_as_grad_cam(doctor):
    image = Image.open(SAMPLES / "Potato.jpg").convert("RGB")
    class_id = doctor.predict(image)[0]["class_id"]
    heat = make_heat(doctor.model, image, class_id)
    assert heat.shape == (7, 7)
    assert np.allclose(heat, grad_cam(doctor.model, eval_transform(image), class_id), atol=1e-4)
