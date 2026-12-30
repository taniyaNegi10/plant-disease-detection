
import tensorflow as tf
import numpy as np
import json
import os

from sklearn.utils.class_weight import compute_class_weight
from data_preprocessing import get_dataset

os.makedirs("models", exist_ok=True)

# Load dataset
train_ds, val_ds, test_ds, class_names, y_train = get_dataset()

# Save class names
with open("models/class_names.json", "w") as file:
    json.dump(class_names, file)

# Handle class imbalance
classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = {
    int(cls): float(weight)
    for cls, weight in zip(classes, weights)
}

# Data augmentation
augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])

# Load pretrained MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# Build model
inputs = tf.keras.Input(shape=(224, 224, 3))

x = augmentation(inputs)

# Convert pixel range from 0-1 to -1 to 1
x = tf.keras.layers.Rescaling(
    scale=2.0,
    offset=-1.0
)(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    len(class_names),
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        "models/best_model.keras",
        monitor="val_loss",
        save_best_only=True
    )
]

# Train
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=5,
    class_weight=class_weights,
    callbacks=callbacks
)

# Save final model
model.save("models/plant_disease_model.keras")

print("Training completed!")
print("Model saved successfully!")
