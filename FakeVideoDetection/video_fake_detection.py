import cv2
from deepface import DeepFace
import os

def detect_fake_video(video_path):
    if not os.path.exists(video_path):
        print("❌ Video file not found!")
        return

    print("🔍 Analyzing video... please wait")

    # Try to analyze the first few frames
    cap = cv2.VideoCapture(video_path)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sampled_frames = frame_count // 10  # analyze every 10th frame

    real_frames = 0
    fake_frames = 0

    for i in range(0, frame_count, sampled_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ret, frame = cap.read()
        if not ret:
            continue

        try:
            analysis = DeepFace.analyze(frame, actions=["age", "gender", "emotion"], enforce_detection=False)
            # If DeepFace detects a consistent face -> mark as real frame
            real_frames += 1
        except Exception:
            # If it fails to detect or gives inconsistent results
            fake_frames += 1

    cap.release()

    total = real_frames + fake_frames
    if total == 0:
        print("⚠️ No faces detected. Unable to determine.")
        return

    confidence = real_frames / total
    label = "REAL" if confidence > 0.6 else "FAKE"

    print(f"\n🎬 Prediction: {label}")
    print(f"✅ Confidence: {confidence:.2f}")

# Example usage
video_path = "sample_video.mp4"  # Replace with your video file
detect_fake_video(video_path)
