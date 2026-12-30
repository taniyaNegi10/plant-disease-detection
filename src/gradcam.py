
import os
import sys
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from PIL import Image, ImageOps

# Project paths
os.makedirs("results", exist_ok=True)

MODEL_PATH = "models/best_model.keras"
CLASS_PATH = "models/class_names.json"

# Check image path
if len(sys.argv) < 2:
    print("Usage: python src/gradcam.py path/to/leaf.jpg")
    sys.exit(1)

image_path = sys.argv[1]

# Load trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Load class names
with open(CLASS_PATH, "r") as file:
    class_names = json.load(file)

# Get MobileNetV2 base model
base_model = model.get_layer("mobilenetv2_1.00_224")

# Create model to extract convolutional features
grad_model = tf.keras.Model(
    inputs=base_model.input,
    outputs=[
        base_model.get_layer("out_relu").output,
        base_model.output
    ]
)

# Load and preprocess image
image = ImageOps.exif_transpose(
    Image.open(image_path)
).convert("RGB")

original_image = np.array(image)

resized_image = image.resize((224, 224))

image_array = np.array(
    resized_image,
    dtype=np.float32
) / 255.0

input_tensor = tf.convert_to_tensor(
    image_array[np.newaxis, ...]
)

# Calculate Grad-CAM
with tf.GradientTape() as tape:

    # Same preprocessing as the trained model
    x = model.get_layer("sequential")(
        input_tensor,
        training=False
    )

    x = model.get_layer("rescaling")(x)

    # Extract feature maps
    conv_outputs, features = grad_model(
        x,
        training=False
    )

    # Classification head
    pooled = model.get_layer(
        "global_average_pooling2d"
    )(features)

    dropped = model.get_layer("dropout")(
        pooled,
        training=False
    )

    predictions = model.get_layer("dense")(dropped)

    predicted_index = tf.argmax(
        predictions[0]
    )

    class_score = predictions[:, predicted_index]

# Calculate gradients
grads = tape.gradient(
    class_score,
    conv_outputs
)

# Calculate channel importance
pooled_grads = tf.reduce_mean(
    grads,
    axis=(0, 1, 2)
)

# Generate heatmap
conv_outputs = conv_outputs[0]

heatmap = tf.reduce_sum(
    conv_outputs * pooled_grads,
    axis=-1
)

heatmap = tf.maximum(heatmap, 0)

heatmap = heatmap / (
    tf.reduce_max(heatmap) + tf.keras.backend.epsilon()
)

heatmap = heatmap.numpy()

# Prediction details
confidence = float(
    predictions[0, predicted_index].numpy() * 100
)

predicted_disease = class_names[
    int(predicted_index.numpy())
]

print("Predicted Disease:", predicted_disease)
print("Confidence:", round(confidence, 2), "%")

# Display original image and Grad-CAM
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.imshow(original_image)
plt.title("Original Leaf Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(original_image)
plt.imshow(
    heatmap,
    cmap="jet",
    alpha=0.4,
    extent=(0, original_image.shape[1],
            original_image.shape[0], 0)
)
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.suptitle(
    f"{predicted_disease} ({confidence:.2f}%)"
)

plt.tight_layout()

# Save result
plt.savefig(
    "results/gradcam_sample.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Grad-CAM visualization saved successfully!")
