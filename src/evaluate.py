
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from data_preprocessing import get_dataset

# Load dataset
train_ds, val_ds, test_ds, class_names, y_train = get_dataset()

# Load trained model
model = tf.keras.models.load_model(
    "models/best_model.keras"
)

# Evaluate
loss, accuracy = model.evaluate(test_ds)

print("\nTest Loss:", loss)
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# Predictions
y_true = np.concatenate([
    labels.numpy() for images, labels in test_ds
])

predictions = model.predict(test_ds)
y_pred = np.argmax(predictions, axis=1)

# Classification report
print("\nClassification Report:\n")

print(classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

print("Confusion Matrix Shape:", cm.shape)

print("\nEvaluation completed!")

# Create results directory
import os
os.makedirs("results", exist_ok=True)

# Plot confusion matrix
plt.figure(figsize=(16, 14))

plt.imshow(cm, interpolation="nearest", cmap="Greens")
plt.title("Plant Disease Detection - Confusion Matrix")
plt.colorbar()

plt.xticks(
    np.arange(len(class_names)),
    class_names,
    rotation=90
)

plt.yticks(
    np.arange(len(class_names)),
    class_names
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.tight_layout()

# Save visualization
plt.savefig(
    "results/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Confusion matrix saved successfully!")