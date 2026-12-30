
import tensorflow as tf
import numpy as np
import json
import sys

from PIL import Image

if len(sys.argv) < 2:
    print("Usage: python src/predict.py path/to/image.jpg")
    sys.exit(1)

image_path = sys.argv[1]

# Load model
model = tf.keras.models.load_model(
    "models/best_model.keras"
)

# Load class names
with open("models/class_names.json", "r") as file:
    class_names = json.load(file)

# Load image
image = Image.open(image_path).convert("RGB")
image = image.resize((224, 224))

image_array = np.array(image, dtype=np.float32) / 255.0

image_array = np.expand_dims(image_array, axis=0)

# Predict
predictions = model.predict(image_array)

predicted_index = np.argmax(predictions[0])
confidence = predictions[0][predicted_index] * 100

print("\nPredicted Disease:", class_names[predicted_index])
print("Confidence:", round(float(confidence), 2), "%")

print("\nTop 3 Predictions:")

top_indices = np.argsort(predictions[0])[-3:][::-1]

for index in top_indices:
    print(
        class_names[index],
        ":",
        round(float(predictions[0][index] * 100), 2),
        "%"
    )
