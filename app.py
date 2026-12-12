import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models, transforms

st.set_page_config(
    page_title="CapsiLeaf — 18-Class Chili Cultivar Classifier",
    page_icon="🌶️",
    layout="wide",
)

torch.set_num_threads(min(4, os.cpu_count() or 2))

APP_DIR = Path(__file__).resolve().parent
RUN3_DIR = APP_DIR / "runs" / "Run3_ResNet50_Adam_LR0.001_10Epochs"
MODEL_PATH = RUN3_DIR / "best_resnet50.pth"
CLASS_NAMES_PATH = APP_DIR / "class_names.json"
CONFIG_PATH = RUN3_DIR / "run_config.json"
LOG_PATH = RUN3_DIR / "training_log.csv"
REPORT_PATH = RUN3_DIR / "test_classification_report.txt"
CURVE_PATH = RUN3_DIR / "accuracy_loss_curve.jpg"
CM_PATH = RUN3_DIR / "test_confusion_matrix.jpg"
DATASET_CSV_PATH = APP_DIR / "dataset_summary_18class.csv"


def format_label(raw_name: str) -> str:
    return raw_name.replace("_", " ").replace("(", " (").title().replace("  ", " ")


@st.cache_data
def load_metadata():
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        class_names = json.load(f)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        run_config = json.load(f)
    return class_names, run_config


@st.cache_resource
def load_model(num_classes: int):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def predict_and_gradcam(model: nn.Module, pil_img: Image.Image, compute_cam: bool):
    crop_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
    ])
    tensor_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    rgb_img = ImageOps.exif_transpose(pil_img).convert("RGB")
    cropped_img = crop_tf(rgb_img)
    input_tensor = tensor_tf(cropped_img).unsqueeze(0)

    if not compute_cam:
        with torch.no_grad():
            probs = torch.softmax(model(input_tensor), dim=1).squeeze(0).numpy()
        return probs, cropped_img, None

    activations, gradients = [], []

    def fwd_hook(_module, _inp, output):
        activations.append(output)
        output.register_hook(lambda grad: gradients.append(grad))

    handle = model.layer4[-1].register_forward_hook(fwd_hook)
    try:
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).detach().numpy()
            logits[0, int(np.argmax(probs))].backward()

        act = activations[0].detach().squeeze(0)
        grad = gradients[0].detach().squeeze(0)
        weights = grad.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * act).sum(dim=0)).numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        cam_resized = np.array(
            Image.fromarray((cam * 255).astype(np.uint8)).resize((224, 224), Image.Resampling.BILINEAR)
        ) / 255.0
        heatmap_rgb = (plt.get_cmap("jet")(cam_resized)[:, :, :3] * 255).astype(np.uint8)
        overlay = np.clip(
            0.58 * np.array(cropped_img, dtype=np.float32) + 0.42 * heatmap_rgb.astype(np.float32),
            0,
            255,
        ).astype(np.uint8)
        overlay_img = Image.fromarray(overlay)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    return probs, cropped_img, overlay_img


class_names, run_config = load_metadata()
model = load_model(len(class_names))

with st.sidebar:
    st.title("🌶️ CapsiLeaf")
    st.caption("18-Class Chili Cultivar Identification")
    st.divider()
    st.markdown("**Active Model (Run 3)**")
    st.markdown(
        f"- **Backbone:** ResNet-50 (`IMAGENET1K_V2`)\n"
        f"- **Optimizer:** Adam (`lr = {run_config['learning_rate']}`)\n"
        f"- **Epochs:** {run_config['epochs']} (Best: Epoch {run_config['best_epoch']})\n"
        f"- **Best Val Acc:** `{run_config['best_val_acc'] * 100:.2f}%`\n"
        f"- **Blind Test Acc:** `{run_config['blind_test_acc'] * 100:.2f}%`"
    )
    st.divider()
    show_gradcam = st.toggle("Show Grad-CAM attention heatmap", value=True)
    top_k = st.slider("Top predictions to show", min_value=3, max_value=8, value=5)

st.title("CapsiLeaf: 18-Class Chili Cultivar Leaf Classifier")
st.caption("Thesis Defense Showcase — Zero-Leakage ResNet-50 Transfer Learning Pipeline")

tab_demo, tab_metrics, tab_about = st.tabs([
    "🔍 Live Leaf Classifier",
    "📊 Model Performance (Run 3)",
    "🧬 Dataset & Pipeline",
])

with tab_demo:
    uploaded = st.file_uploader("Upload a chili leaf photo (.jpg, .jpeg, .png)", type=["jpg", "jpeg", "png"])

    if uploaded is not None:
        pil_img = Image.open(uploaded)
        with st.spinner("Running ResNet-50 inference..."):
            probs, cropped_img, gradcam_img = predict_and_gradcam(model, pil_img, compute_cam=show_gradcam)

        top_indices = np.argsort(probs)[::-1][:top_k]
        pred_raw = class_names[top_indices[0]]
        pred_conf = float(probs[top_indices[0]]) * 100.0

        col_img, col_pred = st.columns([1.05, 1.2], gap="large")
        with col_img:
            if show_gradcam and gradcam_img is not None:
                c1, c2 = st.columns(2)
                with c1:
                    st.image(cropped_img, caption="Model Input (224×224 Crop)", width="stretch")
                with c2:
                    st.image(gradcam_img, caption="Grad-CAM Focus (Layer 4)", width="stretch")
            else:
                st.image(cropped_img, caption="Model Input (224×224 Crop)", width="stretch")

        with col_pred:
            st.subheader(f"Predicted: {format_label(pred_raw)}")
            st.metric("Confidence", f"{pred_conf:.2f}%")
            st.markdown(f"**Top-{top_k} Class Probabilities**")

            top_df = pd.DataFrame({
                "Cultivar": [format_label(class_names[i]) for i in top_indices],
                "Folder Key": [class_names[i] for i in top_indices],
                "Confidence (%)": [round(float(probs[i]) * 100.0, 2) for i in top_indices],
            })
            for _, row in top_df.iterrows():
                st.write(f"**{row['Cultivar']}** — `{row['Confidence (%)']:.2f}%`")
                st.progress(min(max(row["Confidence (%)"] / 100.0, 0.0), 1.0))

            with st.expander("View raw probability table"):
                st.dataframe(top_df, width="stretch", hide_index=True)
    else:
        st.info("Upload any chili leaf image from your blind test set or camera to run live classification.")

with tab_metrics:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Blind Test Accuracy", "91.98%", "149 / 162 correct")
    m2.metric("Best Validation Acc", f"{run_config['best_val_acc'] * 100:.2f}%", f"Epoch {run_config['best_epoch']}")
    m3.metric("Macro F1-Score", "0.9166", "Weighted: 0.9219")
    m4.metric("95% Wilson CI", "86.8% – 95.3%", "18 Cultivars")

    st.divider()
    c_curve, c_cm = st.columns([1.05, 1.0], gap="large")
    with c_curve:
        st.subheader("Training & Validation Curves")
        if CURVE_PATH.exists():
            st.image(str(CURVE_PATH), width="stretch")
    with c_cm:
        st.subheader("18×18 Blind-Test Confusion Matrix")
        if CM_PATH.exists():
            st.image(str(CM_PATH), width="stretch")

    st.divider()
    if REPORT_PATH.exists():
        st.subheader("Blind-Test Classification Report")
        st.code(REPORT_PATH.read_text(encoding="utf-8"), language="text")

    if LOG_PATH.exists():
        with st.expander("Epoch-by-Epoch Training Log (CSV)"):
            st.dataframe(pd.read_csv(LOG_PATH), width="stretch", hide_index=True)

with tab_about:
    st.subheader("Zero-Leakage Experimental Pipeline")
    st.markdown(
        """
        1. **Stratified 80 / 10 / 10 Split Before Augmentation:** 1,484 raw leaf photographs across 18 chili cultivars were partitioned first so validation (`143`) and blind test (`162`) leaves remain strictly unseen.
        2. **11× Camera-Realistic Offline Augmentation (Train Only):** 10 OpenCV transformations expanded the 1,179 training leaves to **12,969** training images.
        3. **ResNet-50 Fine-Tuning (Run 3):** Pretrained `IMAGENET1K_V2` weights fine-tuned with **Adam (`lr = 0.001`)**, batch size `32`, FP16 AMP on an RTX 3060 (6 GB VRAM), retaining the optimal Epoch 4 checkpoint via validation-gated saving.
        """
    )
    if DATASET_CSV_PATH.exists():
        st.subheader("18-Class Dataset Breakdown")
        st.dataframe(pd.read_csv(DATASET_CSV_PATH), width="stretch", hide_index=True)