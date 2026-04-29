"""
streamlit_app.py
================
Optional Streamlit web interface for the Crop Disease Detection project.

Run with:
    streamlit run app/streamlit_app.py

Author: Crop Disease Detection Project
"""

import os
import sys
import json
import tempfile

# Add project root to path so src/ modules are importable
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

try:
    import streamlit as st
    from PIL import Image
    from src.predict import predict_image, save_prediction_visualization
except ImportError as e:
    raise ImportError(
        f"Missing dependency: {e}\n"
        "Install with: pip install streamlit Pillow"
    ) from e


# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌿 Crop Disease Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .main { background: #f0f7f0; }
    .stApp { font-family: 'Segoe UI', sans-serif; }
    .result-box {
        background: #ffffff;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.12);
    }
    .confidence-high { color: #27ae60; font-weight: bold; font-size: 1.3em; }
    .confidence-low  { color: #e74c3c; font-weight: bold; font-size: 1.3em; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Title ─────────────────────────────────────────────────────────────────────
st.title("🌿 Crop Disease Detection")
st.markdown(
    "**Upload a leaf image to identify crop diseases using deep learning.**\n\n"
    "Powered by MobileNetV2 transfer learning · PlantVillage dataset · 38 classes"
)

st.divider()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    model_path = st.text_input(
        "Model path",
        value=os.path.join(PROJECT_ROOT, "models", "best_model.keras"),
        help="Path to the trained .keras model file",
    )
    class_names_path = st.text_input(
        "Class names JSON",
        value=os.path.join(PROJECT_ROOT, "outputs", "class_names.json"),
    )
    image_size = st.selectbox("Image size", [224, 128], index=0)
    top_k = st.slider("Top-K predictions", min_value=3, max_value=10, value=5)

    st.divider()
    st.markdown("### ℹ️ About")
    st.markdown(
        "This tool uses a **MobileNetV2** model trained on the "
        "[PlantVillage](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) "
        "dataset to classify **38 plant disease classes**."
    )

# ── Main UI ───────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1, 1], gap="large")

with col1:
    st.subheader("📤 Upload Leaf Image")
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Upload a clear photo of a plant leaf",
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

with col2:
    st.subheader("🔍 Prediction Result")

    if uploaded_file is not None:
        # Validate model and class names
        model_ok  = os.path.isfile(model_path)
        names_ok  = os.path.isfile(class_names_path)

        if not model_ok:
            st.error(f"❌ Model not found at: `{model_path}`\nPlease train the model first.")
        elif not names_ok:
            st.error(f"❌ class_names.json not found at: `{class_names_path}`\nRun preprocessing first.")
        else:
            # Load class names
            try:
                with open(class_names_path) as f:
                    class_names = json.load(f)
            except Exception as e:
                st.error(f"Could not load class names: {e}")
                class_names = None

            if class_names:
                # Save uploaded image to a temp file
                with tempfile.NamedTemporaryFile(
                    suffix=os.path.splitext(uploaded_file.name)[-1],
                    delete=False,
                ) as tmp:
                    image.save(tmp.name)
                    tmp_path = tmp.name

                with st.spinner("🔄 Running inference …"):
                    try:
                        result = predict_image(
                            image_path=tmp_path,
                            model_path=model_path,
                            class_names=class_names,
                            image_size=(image_size, image_size),
                            top_k=top_k,
                        )

                        pred_class   = result["predicted_class"]
                        confidence   = result["confidence"]
                        top_k_preds  = result["top_k_predictions"]

                        # Readable labels
                        plant  = pred_class.split("___")[0].replace("_", " ") if "___" in pred_class else "Unknown"
                        disease = pred_class.split("___")[-1].replace("_", " ") if "___" in pred_class else pred_class

                        conf_class = "confidence-high" if confidence >= 0.80 else "confidence-low"

                        st.markdown(
                            f"""
                            <div class="result-box">
                                <h3>🌱 Plant: {plant}</h3>
                                <h3>🦠 Condition: {disease}</h3>
                                <p class="{conf_class}">Confidence: {confidence * 100:.1f}%</p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        st.markdown("#### Top Predictions")
                        for cls_name, prob in top_k_preds:
                            short = cls_name.split("___")[-1].replace("_", " ") if "___" in cls_name else cls_name
                            st.progress(float(prob), text=f"{short}  —  {prob * 100:.1f}%")

                    except FileNotFoundError as e:
                        st.error(f"File not found: {e}")
                    except ValueError as e:
                        st.error(f"Prediction error: {e}")
                    except Exception as e:
                        st.error(f"Unexpected error: {type(e).__name__}: {e}")
                    finally:
                        try:
                            os.unlink(tmp_path)
                        except OSError:
                            pass
    else:
        st.info("👈 Upload a leaf image to get started.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<div style='text-align:center; color:#888; font-size:0.85em;'>"
    "Crop Disease Detection · MobileNetV2 · PlantVillage Dataset · Semester Project"
    "</div>",
    unsafe_allow_html=True,
)
