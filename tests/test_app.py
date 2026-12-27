import pytest
from streamlit.testing.v1 import AppTest

from app.cards import pick_message, result_card
from src.config import PROJECT_DIR


@pytest.fixture
def app():
    return AppTest.from_file(PROJECT_DIR / "app" / "streamlit_app.py", default_timeout=60).run()


def choose(app, way):
    app.get("button_group")[0].set_value(way).run()


@pytest.mark.parametrize("disease, share, kind", [
    ("healthy", 0.9, "healthy"),
    ("Early blight", 0.9, "sick"),
    ("Early blight", 0.59, "unsure"),
    ("healthy", 0.59, "unsure"),
])
def test_message_depends_on_disease_and_confidence(disease, share, kind):
    assert pick_message({"plant": "Potato", "disease": disease, "share": share})[0] == kind


def test_unsure_card_does_not_name_a_disease_as_the_answer():
    guesses = [{"plant": "Potato", "disease": "Early blight", "share": 0.4}]
    assert '<div class="name">Not sure</div>' in result_card(guesses)


def test_style_file_has_no_angle_bracket():
    # Streamlit silently drops a CSS file that contains "<"
    assert "<" not in (PROJECT_DIR / "app" / "style.css").read_text(encoding="utf-8")


def test_sample_photo_and_heatmap(app):
    app.button(key="Potato").click().run()
    assert not app.exception
    app.toggle[0].set_value(True).run()
    assert not app.exception
    assert app.selectbox[0].options[0] == "Potato: Early blight"


def test_upload_shows_a_result(app):
    choose(app, "📁 Upload")
    photo = (PROJECT_DIR / "app" / "samples" / "Corn.jpg").read_bytes()
    app.file_uploader[0].set_value(("corn.jpg", photo, "image/jpeg")).run()
    assert not app.exception
    assert len(app.toggle) == 1


def test_broken_photo_shows_a_message(app):
    choose(app, "📁 Upload")
    app.file_uploader[0].set_value(("broken.jpg", b"not a photo", "image/jpeg")).run()
    assert not app.exception
    assert "could not be opened" in app.error[0].value
