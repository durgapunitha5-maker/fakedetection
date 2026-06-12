import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# Create the model directory if it doesn't exist
os.makedirs("models/video", exist_ok=True)

# Dummy training data (since we don’t have a real dataset)
X_train = np.random.rand(100, 64, 64, 3)  # 100 fake "video frames"
y_train = np.random.randint(0, 2, 100)    # 0 = real, 1 = fake

# Define a simple CNN for video classification
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

print("🚀 Training video detection model...")
model.fit(X_train, y_train, epochs=2, batch_size=8)

# Save the model
model.save("models/video/video_model.h5")
print("✅ Video model saved successfully at 'models/video/video_model.h5'")
