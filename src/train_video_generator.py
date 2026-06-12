import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, Flatten, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import Sequence

DATA_PATH = "data/video"
MAX_FRAMES = 20
IMG_SIZE = 64
BATCH_SIZE = 4

# ---------------------------
# Video Generator
# ---------------------------
class VideoDataGenerator(Sequence):
    def __init__(self, file_paths, labels, batch_size=BATCH_SIZE):
        self.file_paths = file_paths
        self.labels = labels
        self.batch_size = batch_size

    def __len__(self):
        return len(self.file_paths) // self.batch_size

    def __getitem__(self, idx):
        batch_paths = self.file_paths[idx*self.batch_size:(idx+1)*self.batch_size]
        batch_labels = self.labels[idx*self.batch_size:(idx+1)*self.batch_size]

        X, y = [], []

        for i, video_path in enumerate(batch_paths):
            frames = self.load_video(video_path)
            X.append(frames)
            y.append(batch_labels[i])

        return np.array(X), tf.keras.utils.to_categorical(y, 2)

    # Extract frames per video
    def load_video(self, path):
        cap = cv2.VideoCapture(path)
        frames = []
        count = 0

        while count < MAX_FRAMES:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            frame = frame.astype("float32") / 255.0
            frames.append(frame)
            count += 1

        cap.release()

        # pad
        while len(frames) < MAX_FRAMES:
            frames.append(np.zeros((IMG_SIZE, IMG_SIZE, 3)))

        return np.array(frames)


# ---------------------------
# Load file paths
# ---------------------------
real_files = [os.path.join(DATA_PATH, "real", f) for f in os.listdir(DATA_PATH + "/real") if f.endswith(".mp4")]
fake_files = [os.path.join(DATA_PATH, "fake", f) for f in os.listdir(DATA_PATH + "/fake") if f.endswith(".mp4")]

X_paths = real_files + fake_files
y_labels = [0]*len(real_files) + [1]*len(fake_files)

print("Total Videos:", len(X_paths))

# ---------------------------
# Split dataset
# ---------------------------
split = int(0.9 * len(X_paths))
train_paths = X_paths[:split]
train_labels = y_labels[:split]

val_paths = X_paths[split:]
val_labels = y_labels[split:]

train_gen = VideoDataGenerator(train_paths, train_labels)
val_gen = VideoDataGenerator(val_paths, val_labels)

# ---------------------------
# Model
# ---------------------------
model = Sequential([
    TimeDistributed(Conv2D(32, (3,3), activation="relu"), input_shape=(MAX_FRAMES, IMG_SIZE, IMG_SIZE, 3)),
    TimeDistributed(MaxPooling2D((2,2))),
    TimeDistributed(Conv2D(64, (3,3), activation="relu")),
    TimeDistributed(MaxPooling2D((2,2))),
    TimeDistributed(Flatten()),
    
    LSTM(64),
    Dense(64, activation="relu"),
    Dropout(0.5),
    Dense(2, activation="softmax")
])

model.compile(optimizer=Adam(1e-4), loss="categorical_crossentropy", metrics=["accuracy"])

model.summary()

# ---------------------------
# Train
# ---------------------------
model.fit(train_gen, validation_data=val_gen, epochs=10)

# ---------------------------
# Save
# ---------------------------
os.makedirs("models/video", exist_ok=True)
model.save("models/video/video_lstm_cnn.h5")

print("Model saved successfully!")
