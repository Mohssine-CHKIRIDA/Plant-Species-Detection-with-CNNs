
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

from PIL import Image


# ==========================================
# 1. CONFIGURATION
# ==========================================

IMG_SIZE = 160

BASE_DIR = Path(__file__).parent

st.set_page_config(
    page_title="Plant Species Detector",
    page_icon="🌼"
)


# ==========================================
# 2. LOAD MODEL AND LABELS
# ==========================================

@st.cache_resource
def load_assets():

    model = tf.keras.models.load_model(
        BASE_DIR / "best_plant_species_model.keras"
    )

    with open(
        BASE_DIR / "species_labels.json",
        "r",
        encoding="utf-8"
    ) as f:

        labels = json.load(f)

    return model, labels


model, labels = load_assets()


# ==========================================
# 3. STREAMLIT INTERFACE
# ==========================================

st.title("Plant Species Classifier")

st.caption(
    "Trained on tf_flowers "
    "(daisy, dandelion, roses, sunflowers, tulips)"
)


uploaded = st.file_uploader(
    "Upload a flower image",
    type=["jpg", "jpeg", "png"]
)


# ==========================================
# 4. IMAGE PREDICTION
# ==========================================

if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")

    st.image(
        image,
        caption="Uploaded image",
        use_container_width=True
    )

    resized = image.resize((IMG_SIZE, IMG_SIZE))

    arr = np.expand_dims(
        np.array(resized, dtype=np.float32),
        axis=0
    )

    probs = model.predict(arr, verbose=0)[0]


    # Get top 3 predictions

    top3_idx = np.argsort(probs)[::-1][:3]

    best_idx = int(top3_idx[0])

    best_conf = float(probs[best_idx])


    # Display the best prediction

    st.subheader(
        f"Top Prediction: {labels[best_idx].title()} "
        f"({best_conf:.1%})"
    )


    if best_conf < 0.60:

        st.warning(
            "Low confidence: image may be blurry, "
            "off-angle, or outside the 5 trained species."
        )


    # Display top 3 predictions

    st.write("### Top-3 Species Probabilities")

    chart_data = {
        labels[int(i)].title(): float(probs[int(i)])
        for i in top3_idx
    }

    st.bar_chart(chart_data)
