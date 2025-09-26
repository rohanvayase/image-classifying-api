import streamlit as st
import requests
from PIL import Image
import io
import matplotlib.pyplot as plt

st.set_page_config(page_title="Image Classification Demo", page_icon="🖼️", layout="centered")
st.title("🖼️ Image Classification Demo")

base = st.text_input("API base URL", "http://localhost:8000")

# Helper: bar chart for top-k predictions
def show_topk_bar(preds, title="Top-K Predictions"):
    labels = [p["label"] for p in preds]
    probs = [p["prob"] for p in preds]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(labels, probs)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_title(title)
    for i, v in enumerate(probs):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    plt.xticks(rotation=30, ha="right")
    st.pyplot(fig, clear_figure=True)

with st.expander("Labels"):
    if st.button("Fetch labels"):
        try:
            r = requests.get(f"{base}/labels", timeout=30)
            st.json(r.json())
        except Exception as e:
            st.error(str(e))

st.header("Single Image")
img_file = st.file_uploader("Upload an image", type=["jpg","jpeg","png"])
k = st.number_input("Top-K", 1, 10, 5)
if st.button("Predict") and img_file is not None:
    # Preview
    st.image(Image.open(io.BytesIO(img_file.getvalue())), caption=img_file.name, use_column_width=True)
    # Call API
    files = {"file": (img_file.name, img_file.getvalue(), img_file.type)}
    try:
        r = requests.post(f"{base}/predict", files=files, params={"top_k": int(k)}, timeout=60)
        r.raise_for_status()
        preds = r.json()
        # Visualize + raw JSON
        show_topk_bar(preds, "Top-K Predictions")
        with st.expander("Raw JSON"):
            st.json(preds)
    except Exception as e:
        st.error(str(e))

st.header("Batch Images")
batch_files = st.file_uploader("Upload multiple images", type=["jpg","jpeg","png"], accept_multiple_files=True)
k2 = st.number_input("Top-K (batch)", 1, 10, 5, key="k2")
if st.button("Predict Batch") and batch_files:
    try:
        files = [("files", (f.name, f.getvalue(), f.type)) for f in batch_files]
        r = requests.post(f"{base}/predict-batch", files=files, params={"top_k": int(k2)}, timeout=120)
        r.raise_for_status()
        data = r.json()
        for item in data.get("results", []):
            name = item.get("filename")
            preds = item.get("preds", [])
            # Find original upload to preview
            preview = next((bf for bf in batch_files if bf.name == name), None)
            if preview is not None:
                st.image(Image.open(io.BytesIO(preview.getvalue())), caption=name, use_column_width=True)
            if preds:
                show_topk_bar(preds, f"Top-K for {name}")
            with st.expander(f"Raw JSON: {name}"):
                st.json(preds)
    except Exception as e:
        st.error(str(e))