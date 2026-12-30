
import hashlib
import json
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).parent
LOW_CONFIDENCE = 70
CLOSE_MARGIN = 15

st.set_page_config(
    page_title="LeafCheck | Plant disease detection",
    page_icon="🌿",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:wght@600;800&family=Source+Sans+3:wght@400;600&display=swap');
.stApp, .stApp p, .stApp button {font-family:'Source Sans 3',sans-serif;}
.stApp h1, .stApp h2, .stApp h3, .verdict b {font-family:'Bricolage Grotesque',sans-serif;}
.block-container {max-width:1100px; padding-top:3.5rem;}
.hero {background:#173826; border-radius:20px; padding:2rem 2.2rem; margin-bottom:1.5rem;}
.hero h1 {color:#fff; margin:0; padding:0; font-size:clamp(1.9rem,4vw,3rem);}
.hero p {color:#cfe3d4; margin:.6rem 0 0; font-size:1.1rem;}
.verdict {border-left:6px solid var(--c); background:#fff; color:#18261d;
          border-radius:12px; padding:1.1rem 1.3rem; margin-bottom:1.2rem;}
.verdict b {display:block; font-size:1.8rem; line-height:1.2; color:#18261d;}
.verdict span {color:var(--c); font-weight:600;}
.row {display:flex; justify-content:space-between; gap:1rem; margin-top:.8rem;}
.track {height:10px; background:#dfe6dd; border-radius:8px; overflow:hidden;}
.fill {height:100%; background:#2f7d4a; border-radius:8px; animation:grow .7s ease-out;}
@keyframes grow {from {width:0}}
@media (prefers-reduced-motion:reduce) {.fill {animation:none}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    return tf.keras.models.load_model(
        BASE_DIR / "models" / "best_model.keras"
    )


@st.cache_data
def load_classes():
    with open(BASE_DIR / "models" / "class_names.json") as file:
        return json.load(file)


def pretty(label):
    """'Tomato__Target_Spot' -> ('Tomato', 'Target spot')"""
    words = label.replace("_", " ").split()
    size = 2 if words[0] == "Pepper" else 1
    plant = "Bell pepper" if size == 2 else words[0]
    rest = words[size:]
    if rest and rest[0] == plant:
        rest = rest[1:]
    return plant, " ".join(rest).capitalize() or "Unknown"


# --------------------------------------------------
# GRAD-CAM FUNCTION - ADDED
# --------------------------------------------------

def generate_gradcam(image, predicted_index):

    base_model = model.get_layer("mobilenetv2_1.00_224")

    grad_model = tf.keras.Model(
        inputs=base_model.input,
        outputs=[
            base_model.get_layer("out_relu").output,
            base_model.output
        ]
    )

    resized_image = image.resize((224, 224))

    image_array = np.array(
        resized_image,
        dtype=np.float32
    ) / 255.0

    input_tensor = tf.convert_to_tensor(
        image_array[np.newaxis, ...]
    )

    with tf.GradientTape() as tape:

        x = model.get_layer("sequential")(
            input_tensor,
            training=False
        )

        x = model.get_layer("rescaling")(x)

        conv_outputs, features = grad_model(
            x,
            training=False
        )

        pooled = model.get_layer(
            "global_average_pooling2d"
        )(features)

        dropped = model.get_layer("dropout")(
            pooled,
            training=False
        )

        predictions = model.get_layer("dense")(dropped)

        class_score = predictions[:, predicted_index]

    gradients = tape.gradient(
        class_score,
        conv_outputs
    )

    pooled_gradients = tf.reduce_mean(
        gradients,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        conv_outputs * pooled_gradients,
        axis=-1
    )

    heatmap = tf.maximum(heatmap, 0)

    heatmap = heatmap / (
        tf.reduce_max(heatmap) +
        tf.keras.backend.epsilon()
    )

    heatmap = heatmap.numpy()

    # Resize heatmap to original image dimensions
    heatmap_image = Image.fromarray(
        np.uint8(heatmap * 255)
    )

    heatmap_image = heatmap_image.resize(
        image.size,
        Image.Resampling.BILINEAR
    )

    # Apply colour map
    colored_heatmap = plt.get_cmap("jet")(
        np.array(heatmap_image) / 255.0
    )[..., :3]

    colored_heatmap = Image.fromarray(
        np.uint8(colored_heatmap * 255)
    )

    # Overlay heatmap on original image
    overlay = Image.blend(
        image.convert("RGB"),
        colored_heatmap,
        alpha=0.4
    )

    return overlay


def predict(image):
    array = np.array(
        image.resize((224, 224)),
        dtype=np.float32
    ) / 255.0

    return model.predict(
        array[None, ...],
        verbose=0
    )[0]


with st.sidebar:
    st.header("Photo tips")
    st.markdown("- Show one leaf, filling most of the frame\n"
                "- Use daylight and avoid harsh shadows\n"
                "- Keep the spots in sharp focus\n"
                "- Use a plain background")

st.markdown(
    '<div class="hero"><h1>🌿 LeafCheck</h1>'
    '<p>Upload a photo of a leaf to see which disease it most resembles.</p></div>',
    unsafe_allow_html=True
)

try:
    model = load_model()
    class_names = load_classes()

except Exception as error:
    st.error(
        "The model could not be loaded. "
        "Check that both files are in the models folder."
    )

    with st.expander("Error details"):
        st.code(str(error))

    st.stop()


with st.sidebar:
    with st.expander(f"Supported conditions ({len(class_names)})"):
        for name in class_names:
            plant, condition = pretty(name)
            st.write(f"{plant}: {condition}")


left, right = st.columns([1, 1.1], gap="large")


with left:

    source = st.radio(
        "Photo source",
        ["Upload file", "Use camera"],
        horizontal=True
    )

    if source == "Upload file":
        file = st.file_uploader(
            "Leaf image",
            type=["jpg", "jpeg", "png"]
        )
    else:
        file = st.camera_input("Take a photo of the leaf")

    image = None
    key = None

    if file is not None:
        try:
            image = ImageOps.exif_transpose(
                Image.open(file)
            ).convert("RGB")

            key = hashlib.md5(
                file.getvalue()
            ).hexdigest()

        except Exception:
            st.error(
                "This file could not be read. Try another JPG or PNG."
            )

    if image is not None:

        st.image(
            image,
            caption="Uploaded Plant Image",
            width="stretch"
        )

        if st.button(
            "Analyze leaf",
            type="primary",
            width="stretch"
        ):

            with st.spinner("Analyzing leaf..."):

                predictions = predict(image)

                predicted_index = int(
                    np.argmax(predictions)
                )

                # Generate Grad-CAM for predicted class
                gradcam_image = generate_gradcam(
                    image,
                    predicted_index
                )

                st.session_state.result = (
                    key,
                    predictions,
                    gradcam_image
                )


with right:

    result = st.session_state.get("result")

    if image is None:

        st.subheader("Your result appears here")
        st.write("Add a leaf photo to get started.")

    elif not result or result[0] != key:

        st.subheader("Photo ready")
        st.write("Select **Analyze leaf** to see the result.")

    else:

        probs = result[1]
        gradcam_image = result[2]

        top = np.argsort(probs)[::-1][:3]
        scores = probs[top] * 100

        plant, condition = pretty(class_names[top[0]])

        unsure = scores[0] < LOW_CONFIDENCE or (
            len(scores) > 1 and scores[0] - scores[1] < CLOSE_MARGIN
        )

        healthy = "healthy" in condition.lower()

        color = "#a15c07" if unsure else "#1f7a44" if healthy else "#a63d2a"

        status = (
            "Uncertain result" if unsure else
            "Looks healthy" if healthy else
            "Likely disease"
        )

        st.markdown(
            f'<div class="verdict" style="--c:{color}"><span>{status}</span>'
            f'<b>{escape(condition)}</b>{escape(plant)}, {scores[0]:.1f}% model confidence</div>',
            unsafe_allow_html=True
        )

        if unsure:
            st.warning(
                "The model is not sure. Compare the matches below and "
                "try a clearer photo before acting on this."
            )

        st.subheader("Closest matches")

        for index, score in zip(top, scores):

            name = " – ".join(pretty(class_names[index]))

            st.markdown(
                f'<div class="row"><span>{escape(name)}</span><span>{score:.1f}%</span></div>'
                f'<div class="track"><div class="fill" style="width:{score:.1f}%"></div></div>',
                unsafe_allow_html=True
            )

        # --------------------------------------------------
        # GRAD-CAM DISPLAY - ADDED
        # --------------------------------------------------

        st.subheader("Grad-CAM Visualization")

        st.write(
            "The heatmap highlights image regions that influenced "
            "the model's prediction."
        )

        original_col, heatmap_col = st.columns(2)

        with original_col:
            st.image(
                image,
                caption="Original leaf image",
                width="stretch"
            )

        with heatmap_col:
            st.image(
                gradcam_image,
                caption="Grad-CAM heatmap overlay",
                width="stretch"
            )

        st.caption(
            "Grad-CAM explains model behaviour; it does not confirm "
            "that a highlighted region contains disease."
        )

        st.subheader("Next steps")

        if healthy and not unsure:

            st.write(
                "Keep checking the plant regularly for new spots or yellowing."
            )

        else:

            st.write(
                "Isolate the plant if you can, remove badly affected leaves, "
                "avoid wetting the foliage, and show a sample to a local "
                "agriculture expert before applying any treatment."
            )

        report = "\n".join(
            f"{class_names[i]}: {probs[i] * 100:.2f}%"
            for i in top
        )

        st.download_button(
            "Download report",
            f"LeafCheck result: {status}\n{report}\n",
            file_name="leafcheck_report.txt"
        )


st.caption(
    "This is an AI prediction, not a confirmed agricultural diagnosis."
)
