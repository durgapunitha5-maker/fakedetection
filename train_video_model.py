import os
import numpy as np
import cv2
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, Conv2D, MaxPooling2D, LSTM, TimeDistributed
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

# -----------------------------
# VIDEO DATASET LOCATION
# -----------------------------
DATASET_PATH = "data/video_dataset"   # create this folder manually

# -----------------------------
# FRAME EXTRACTION FUNCTION
# -----------------------------
def load_video_frames(video_path, max_frames=20):
    frames = []
    cap = cv2.VideoCapture(video_path)

    count = 0
    while True:
        ret, frame = cap.read()
        if not ret or count >= max_frames:
            break

        frame = cv2.resize(frame, (64, 64))
        frame = frame.astype("float32") / 255.0
        frames.append(frame)
        count += 1

    cap.release()

    # pad shorter videos
    while len(frames) < max_frames:
        frames.append(np.zeros((64, 64, 3)))

    return np.array(frames)

# -----------------------------
# LOAD ENTIRE DATASET
# -----------------------------
def load_dataset():
    X = []
    y = []

    for label in ["real", "fake"]:
        folder = os.path.join(DATASET_PATH, label)
        if not os.path.exists(folder):
            continue

        for file in os.listdir(folder):
            if file.endswith(".mp4"):
                video_path = os.path.join(folder, file)
                frames = load_video_frames(video_path)

                X.append(frames)
                y.append(0 if label == "real" else 1)

    return np.array(X), np.array(y)

print("📌 Loading dataset...")
X, y = load_dataset()
print("Dataset loaded:", X.shape, y.shape)

y = to_categorical(y, 2)

# -----------------------------
# DEFINE CNN + LSTM MODEL
# -----------------------------
model = Sequential([
    TimeDistributed(Conv2D(32, (3,3), activation="relu"), input_shape=(20, 64, 64, 3)),
    TimeDistributed(MaxPooling2D((2,2))),
    TimeDistributed(Conv2D(64, (3,3), activation="relu")),
    TimeDistributed(MaxPooling2D((2,2))),
    TimeDistributed(Flatten()),

    LSTM(64),
    Dense(64, activation="relu"),
    Dropout(0.5),
    Dense(2, activation="softmax")
])

model.compile(loss="categorical_crossentropy", optimizer=Adam(1e-4), metrics=["accuracy"])
model.summary()

# -----------------------------
# TRAIN MODEL
# -----------------------------
print("🔥 Training model...")
model.fit(X, y, epochs=10, batch_size=2)

# -----------------------------
# SAVE MODEL
# -----------------------------
os.makedirs("models/video", exist_ok=True)
model.save("models/video/video_lstm_cnn.h5")
print("🎉 Model saved as models/video/video_lstm_cnn.h5")
