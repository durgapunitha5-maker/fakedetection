import streamlit as st
import matplotlib.pyplot as plt
import cv2

from src.video_infer import predict_video_from_frames

st.title("Video Clarity Based Analysis")

uploaded_video = st.file_uploader(
    "Upload a video file",
    type=["mp4", "avi", "mov"]
)

if uploaded_video:
    with st.spinner("Analyzing video clarity..."):
        result = predict_video_from_frames(uploaded_video)

    if result["status"] != "success":
        st.error(result["message"])
        st.stop()

    # =========================
    # RESULT DISPLAY
    # =========================
    st.subheader("Final Result")
    st.write(f"**Prediction:** {result['label']}")
    st.write(f"**Mean Clarity Score:** {result['mean_clarity']}")
    st.write(f"**Frames Analyzed:** {result['frames_checked']}")

    # =========================
    # CLARITY GRAPH
    # =========================
    st.subheader("Frame-wise Clarity Graph")

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(result["clarity_scores"], marker="o")
    ax.axhline(90, linestyle="--", label="Clarity Threshold = 90")

    ax.set_xlabel("Frame Index")
    ax.set_ylabel("Clarity (Laplacian Variance)")
    ax.legend()

    st.pyplot(fig)

    # =========================
    # SAMPLE FRAMES
    # =========================
    st.subheader("Sample Extracted Frames")

    cols = st.columns(3)
    for i, frame in enumerate(result["frames"][:6]):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        cols[i % 3].image(
            frame,
            caption=f"Frame {i+1}",
            use_container_width=True
        )
