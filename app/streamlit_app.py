import sys
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

APP_DIR = Path(__file__).resolve().parent
sys.path.append(str(APP_DIR.parent))

from app.cards import hero, result_card, steps, with_emoji
from src.predict import LeafDoctor, nice_name

st.set_page_config(page_title="Leaf Doctor", page_icon="🌿")
st.html(APP_DIR / "style.css")


@st.cache_resource
def load_doctor():
    return LeafDoctor()


def choose_sample():
    with st.container(key="samples"):
        columns = st.columns(4)
        for column, path in zip(columns, sorted((APP_DIR / "samples").glob("*.jpg"))):
            column.image(path, width="stretch")
            if column.button(with_emoji(path.stem), key=path.stem, width="stretch"):
                st.session_state["sample"] = path
    st.caption("Lab photos from the PlantVillage dataset (CC BY-NC-SA 4.0). The model never trained on them.")
    return st.session_state.get("sample")


def choose_photo():
    way = st.segmented_control(
        "How do you want to add a leaf?",
        ["🌿 Samples", "📁 Upload", "📷 Camera"],
        default="🌿 Samples",
        required=True,
    )
    if way == "📷 Camera":
        return st.camera_input("Hold one leaf close to the camera")
    if way == "🌿 Samples":
        return choose_sample()
    return st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png", "webp"])


def show_photo(image, guesses):
    box = st.container(key="photo")
    if not st.toggle("🔥 Show where it looked"):
        box.image(image, width="stretch")
        return

    names = [f"{guess['plant']}: {guess['disease']}" for guess in guesses]
    pick = st.selectbox("Which guess?", range(len(names)), format_func=lambda i: names[i])
    box.image(doctor.heatmap(image, guesses[pick]["class_id"]), width="stretch")
    st.caption("Red parts helped this guess the most. Parts in their normal colour helped the least.")


def show_result(file):
    try:
        image = Image.open(file)
        with st.spinner("Looking at the leaf..."):
            guesses = doctor.predict(image)
    except (UnidentifiedImageError, OSError):
        st.error("This photo could not be opened. Please try another one.")
        return

    left, right = st.columns(2)
    with left:
        show_photo(image, guesses)
    right.html(result_card(guesses))


doctor = load_doctor()

st.html(hero())
photo = choose_photo()
if photo:
    show_result(photo)
else:
    st.html(steps())

with st.expander("🌱 Which plants does it know?"):
    plants = sorted({nice_name(label)[0] for label in doctor.classes})
    st.write(" ".join(f":green-badge[{with_emoji(plant)}]" for plant in plants))

with st.expander("📊 How good is it?"):
    lab, field, top3 = st.columns(3)
    lab.metric("Lab photos", "98.3%")
    field.metric("Real field photos", "64.8%")
    top3.metric("Field, in top 3", "92.0%")
    st.caption("Share of right answers on test photos the model had never seen: 5,431 lab and 236 field photos.")

st.caption("Student project. Please ask a local agriculture expert before using any treatment.")
