import streamlit as st
import numpy as np
from PIL import Image
import joblib
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Teachable Machine", page_icon="🤖")
st.title("🤖 Teachable Machine")
st.markdown("**Train AI with your own images — No coding needed!**")

if 'model' not in st.session_state:
    st.session_state.model = None
if 'classes' not in st.session_state:
    st.session_state.classes = {}
if 'trained' not in st.session_state:
    st.session_state.trained = False

# Step 1 - Add Classes
st.header("Step 1 — Add Your Classes")
class_name = st.text_input("Enter class name (e.g. Cat, Dog, Car):")
uploaded_images = st.file_uploader(
    "Upload images for this class (min 3):",
    type=["jpg","jpeg","png"],
    accept_multiple_files=True
)

if st.button("➕ Add Class"):
    if class_name and len(uploaded_images) >= 3:
        st.session_state.classes[class_name] = uploaded_images
        st.success(f"✅ Class '{class_name}' added with {len(uploaded_images)} images!")
    else:
        st.warning("Please enter class name and upload at least 3 images!")

# Show added classes
if st.session_state.classes:
    st.subheader("📚 Added Classes:")
    for cls, imgs in st.session_state.classes.items():
        st.write(f"✅ **{cls}** — {len(imgs)} images")

# Step 2 - Train
st.header("Step 2 — Train Your Model")

def process_image(img_file):
    img = Image.open(img_file).convert("RGB").resize((32, 32))
    return np.array(img).flatten()

if st.button("🚀 Train Model"):
    if len(st.session_state.classes) >= 2:
        X, y = [], []
        for label, imgs in st.session_state.classes.items():
            for img in imgs:
                X.append(process_image(img))
                y.append(label)
        model = RandomForestClassifier(n_estimators=100)
        model.fit(X, y)
        st.session_state.model = model
        st.session_state.trained = True
        st.success("✅ Model trained successfully!")
        st.balloons()
    else:
        st.warning("Add at least 2 classes first!")

# Step 3 - Predict
st.header("Step 3 — Test Your Model")
if st.session_state.trained:
    test_img = st.file_uploader("Upload test image:", type=["jpg","jpeg","png"])
    if test_img:
        img = Image.open(test_img)
        st.image(img, width=200)
        features = process_image(test_img)
        prediction = st.session_state.model.predict([features])[0]
        st.success(f"🎯 Prediction: **{prediction}**")
else:
    st.info("Train your model first!")