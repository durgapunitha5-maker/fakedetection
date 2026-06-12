import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque

st.title("Real-Time Deepfake Detection")

# Load model
MODEL_PATH = "models/video/deepfake_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Face detector
mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.6)

# Preprocess
def preprocess(face):
    face = cv2.resize(face, (224, 224))
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face.astype("float32") / 255.0
    return face

# Auto webcam
def get_webcam():
    for i in [0, 1, 2]:
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            return cap
    return None

run = st.checkbox("Start Detection")
frame_window = st.image([])

# ⭐ STRONG smoothing
scores = deque(maxlen=40)

# ⭐ FIXED CALIBRATED MODEL THRESHOLD
REAL_THRESHOLD = 0.20  # Everything above this will count as REAL

current_label = "Analyzing..."

if run:
    cap = get_webcam()
    if cap is None:
        st.error("No webcam detected!")
        st.stop()

    while True:
        ret, frame = cap.read()
        if not ret:
            st.error("Webcam error!")
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = detector.process(rgb)

        face_found = False

        if results.detections:
            for det in results.detections:
                box = det.location_data.relative_bounding_box

                x = int(box.xmin * w)
                y = int(box.ymin * h)
                bw = int(box.width * w)
                bh = int(box.height * h)

                x1, y1 = max(0, x), max(0, y)
                x2, y2 = min(w, x + bw), min(h, y + bh)

                face = frame[y1:y2, x1:x2]
                if face.size == 0:
                    continue

                face_found = True

                # Predict
                processed = preprocess(face)
                processed = np.expand_dims(processed, axis=0)
                pred = float(model.predict(processed, verbose=0)[0][0])

                scores.append(pred)
                avg_score = sum(scores) / len(scores)

                # ⭐ Final calibrated decision
                if avg_score < REAL_THRESHOLD:
                    label = f"FAKE ({avg_score:.2f})"
                    color = (0, 0, 255)
                else:
                    label = f"REAL ({avg_score:.2f})"
                    color = (0, 200, 0)

                current_label = label

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2
                )

        # If no face found
        if not face_found:
            cv2.putText(frame, "NO FACE DETECTED", (30, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        frame_window.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    cap.release()
