import cv2
import numpy as np
import tempfile

# =========================
# CONFIGURATION
# =========================
FRAME_GAP = 15            # analyze every 15th frame
CLARITY_THRESHOLD = 90.0  # YOUR RULE


# =========================
# CLARITY CALCULATION
# =========================
def calculate_clarity(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clarity_value = cv2.Laplacian(gray, cv2.CV_64F).var()
    return clarity_value


# =========================
# VIDEO ANALYSIS FUNCTION
# =========================
def predict_video_from_frames(uploaded_file):
    try:
        # Save uploaded video temporarily
        temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        temp.write(uploaded_file.read())
        video_path = temp.name
        temp.close()

        cap = cv2.VideoCapture(video_path)

        clarity_scores = []
        frames = []
        count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if count % FRAME_GAP == 0:
                clarity = calculate_clarity(frame)
                clarity_scores.append(clarity)
                frames.append(frame)

            count += 1

        cap.release()

        if len(clarity_scores) == 0:
            return {"status": "error", "message": "No frames extracted"}

        mean_clarity = float(np.mean(clarity_scores))

        # =========================
        # FINAL DECISION (YOUR RULE)
        # =========================
        if mean_clarity > CLARITY_THRESHOLD:
            label = "REAL"
        else:
            label = "FAKE"

        return {
            "status": "success",
            "label": label,
            "mean_clarity": round(mean_clarity, 2),
            "frames_checked": len(clarity_scores),
            "clarity_scores": clarity_scores,
            "frames": frames
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}
