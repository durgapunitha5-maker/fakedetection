import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from collections import deque

st.title("🎥 Real-Time Deepfake Detection (Stabilized)")

MODEL_PATH = "models/video/deepfake_model.keras"
model = tf.keras.models.load_model(MODEL_PATH)

mp_face = mp.solutions.face_detection
detector = mp_face.FaceDetection(model_selection=0, min_detection_confidence=0.5)

# Preprocess function
def preprocess(frame):
    frame = cv2.resize(frame, (224, 224))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame.astype("float32") / 255.0

# Smoothing buffer (holds last N scores)
score_buffer = deque(maxlen=15)  # You can adjust N

run = st.checkbox("Start Webcam")

frame_window = st.image([])

cap = None

THRESHOLD = 0.52

if run:
    cap = cv2.VideoCapture(0)

current_label = "Detecting..."

while run:
    ret, frame = cap.read()
    if not ret:
        st.error("Could not access webcam.")
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)

    pred = None
    face_found = False

    if results.detections:
        for det in results.detections:
            box = det.location_data.relative_bounding_box
            x = int(box.xmin * w)
            y = int(box.ymin * h)
            bw = int(box.width * w)
            bh = int(box.height * h)

            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w, x + bw)
            y2 = min(h, y + bh)

            face = frame[y1:y2, x1:x2]

            if face.size > 0:
                face_found = True
                inp = np.expand_dims(preprocess(face), axis=0)
                raw_pred = float(model.predict(inp, verbose=0)[0][0])

                # Add to smoothing buffer
                score_buffer.append(raw_pred)

                # Stabilized score
                stable_score = sum(score_buffer) / len(score_buffer)

                # Determine final label
                if stable_score > THRESHOLD:
                    final_label = "REAL"
                    color = (0, 255, 0)
                else:
                    final_label = "FAKE"
                    color = (0, 0, 255)

                current_label = f"{final_label} ({stable_score:.2f})"

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, current_label, (x1, y1 - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # If no face → do not change label
    if not face_found:
        cv2.putText(frame, current_label, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)

    frame_window.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

if cap:
    cap.release()
