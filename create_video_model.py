# create_video_model.py
import tensorflow as tf
from tensorflow.keras import layers, models
import os

print("Creating a simple deepfake detection model...")

# Ensure directory exists
os.makedirs("models/video", exist_ok=True)

model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    layers.Conv2D(16, (3,3), activation='relu'),
    layers.MaxPooling2D(),
    
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')  # Real (0) / Fake (1)
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.save("models/video/deepfake_model.keras")
print("Model saved successfully at: models/video/deepfake_model.keras")
