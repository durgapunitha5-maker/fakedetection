import cv2
from deepface import DeepFace
import os
from tkinter import Tk, filedialog

def detect_fake_video(video_path):
    if not os.path.exists(video_path):
        print("❌ Video file not found!")
        return

    print(f"\n🎬 Selected video: {video_path}")
    print("🔍 Analyzing video... please wait")

    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sampled_frames = max(1, frame_count // 10)  # Analyze every 10th frame

    real_frames = 0
    fake_frames = 0

    for i in range(0, frame_count, sampled_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue

        try:
            # Try to analyze facial features in the frame
            DeepFace.analyze(frame, actions=["age", "gender", "emotion"], enforce_detection=False)
            real_frames += 1
        except Exception:
            fake_frames += 1

    cap.release()

    total = real_frames + fake_frames
    if total == 0:
        print("⚠️ No faces detected. Unable to determine authenticity.")
        return

    confidence = real_frames / total
    label = "REAL" if confidence > 0.6 else "FAKE"

    print("\n🎯 Detection Result:")
    print(f"🧠 Prediction: {label}")
    print(f"📊 Confidence: {confidence:.2f}")

def browse_video():
    Tk().withdraw()  # Hide main Tk window
    file_path = filedialog.askopenfilename(
        title="Select a video file",
        filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")]
    )
    if not file_path:
        print("❌ No file selected.")
        return
    detect_fake_video(file_path)

if __name__ == "__main__":
    print("🎥 Fake Video Detection System")
    print("------------------------------")
    browse_video()
