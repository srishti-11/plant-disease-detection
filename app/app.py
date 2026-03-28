import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image
import json
from tensorflow.keras.applications.efficientnet import preprocess_input

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

MODEL_PATH = "efficientnet_model.keras"
LABEL_PATH = "label_map.json"
IMG_SIZE = 224


@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(LABEL_PATH, "r") as f:
        labels = json.load(f)
    labels = {int(k): v.replace("_", " ") for k, v in labels.items()}
    return model, labels


model, labels = load_model_and_labels()


def preprocess_image(image: Image.Image) -> np.ndarray:
    image = image.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(image).astype(np.float32)
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img


def predict_topk(image: Image.Image, k: int = 3):
    x = preprocess_image(image)
    preds = model.predict(x, verbose=0)[0]
    topk_idx = np.argsort(preds)[-k:][::-1]
    results = [(labels[int(i)], float(preds[i])) for i in topk_idx]
    return results


st.markdown(
    """
    <h1 style='text-align:center;'>🌱 Plant Disease Detection</h1>
    <p style='text-align:center; color:gray;'>
    Deep Learning based plant leaf disease classification (EfficientNet-B0 Transfer Learning)
    </p>
    """,
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload a plant leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    with st.spinner("Analyzing leaf..."):
        results = predict_topk(image, k=3)

    best_label, best_conf = results[0]

    st.markdown("### 🧪 Prediction Result")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("Disease Detected")
        st.success(best_label)

    with col2:
        st.markdown("Confidence")
        st.metric("Top-1 Confidence", f"{best_conf*100:.2f} %")

    st.progress(best_conf)

    if best_conf < 0.5:
        st.warning("Low confidence prediction. Image quality may affect results.")

    st.markdown("### 📌 Top 3 Predictions")
    for name, conf in results:
        st.write(f"**{name}** — {conf*100:.2f}%")

st.markdown(
    "<p style='text-align:center; color:gray;'>Built using TensorFlow • EfficientNet • Streamlit</p>",
    unsafe_allow_html=True
)
