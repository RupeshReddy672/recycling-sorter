"""Recycling sorter, Streamlit version (for Streamlit Community Cloud). Same model and code as app.py."""
from pathlib import Path

import streamlit as st
from PIL import Image

from src.inference import classify, explain, load_bundle

ROOT = Path(__file__).parent
st.set_page_config(page_title="Recycling Sorter", layout="wide")


@st.cache_resource  # load the model once per server, not on every click
def get_model():
    return load_bundle(ROOT / "models" / "recycling_sorter.pt")


model, bundle = get_model()
CLASSES = bundle["classes"]
EXAMPLES = sorted((ROOT / "examples").glob("*.jpg"))

st.title("Recycling Sorter")
st.write(
    "Which bin does it go in? An EfficientNet-B0 pretrained on ImageNet, with a new final layer trained on "
    f"{bundle['n_train']} photos. Test accuracy {bundle['test_accuracy']:.0%}; on real-world landfill photos "
    "it drops to 48%. Works best with one item on a plain background, like the training photos."
)

left, right = st.columns(2)
with left:
    upload = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png", "webp"])
    example = st.selectbox("...or pick an example", ["(none)"] + [p.stem for p in EXAMPLES])
    if upload is not None:
        image = Image.open(upload)
    elif example != "(none)":
        image = Image.open(ROOT / "examples" / f"{example}.jpg")
    else:
        image = None
    if image is not None:
        st.image(image, caption="Your photo", width="stretch")

with right:
    if image is None:
        st.info("Upload a photo or pick an example.")
    else:
        probs = classify(model, image, CLASSES)
        top, conf = next(iter(probs.items()))
        if conf < 0.5:
            st.warning(f"Not sure. Best guess: {top} ({conf:.0%}). The model only knows "
                       f"{', '.join(CLASSES)}, so it cannot say \"none of these\".")
        else:
            st.success(f"**{top.capitalize()}** ({conf:.0%} confident)")
        st.bar_chart({"probability": probs}, horizontal=True)
        st.image(explain(model, image), caption="Where the model looked (Grad-CAM)", width=336)
