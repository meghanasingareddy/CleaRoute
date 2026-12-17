"""Standalone single-user Streamlit app (no backend required).

For the full client-server system (video surveillance + reports),
use dashboard.py together with main.py instead:
    uvicorn main:app --reload
    streamlit run dashboard.py
"""
import streamlit as st
from PIL import Image

from model_utils import load_model

st.set_page_config(page_title="CleaRoute", layout="wide")
st.title("CleaRoute – Road Defect Detection Dashboard")


@st.cache_resource(show_spinner="Loading model...")
def get_model():
    return load_model()


try:
    model, model_path = get_model()
except Exception as e:
    st.error(
        f"Could not load a YOLO model ({e}). Place your trained model at "
        "`models/best.pt` (or `models/CleaRoute.pt`) and reload the page."
    )
    st.stop()

st.caption(f"Model: `{model_path}`")
confidence = st.slider("Confidence threshold", 0.05, 0.90, 0.25, 0.05)

uploaded_file = st.file_uploader(
    "Upload a road image", type=["jpg", "png", "jpeg"]
)

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    col1, col2 = st.columns(2)

    with col1:
        st.image(img, caption="Uploaded Image", use_container_width=True)

    results = model(img, conf=confidence)
    result = results[0]
    results_img = result.plot()

    with col2:
        st.image(
            results_img, caption="Detected Defects", use_container_width=True
        )

    boxes = result.boxes
    count = len(boxes) if boxes is not None else 0
    if count:
        st.error(f"🛑 {count} defect(s) detected — Bad Road Condition")
        names = result.names or {}
        st.dataframe(
            [
                {
                    "class": names.get(int(cls_id), str(int(cls_id))),
                    "confidence": round(float(conf), 3),
                }
                for cls_id, conf in zip(boxes.cls.tolist(), boxes.conf.tolist())
            ],
            use_container_width=True,
        )
    else:
        st.success("✅ No defects detected — Good Road Condition")
