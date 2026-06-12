import streamlit as st
from src.text_infer import predict_fake_news

st.set_page_config(layout="wide")

st.title("📰 Fake News Detection")

st.write(
    "Enter a news article, headline, or text below. "
    "The system will analyze whether it is **REAL** or **FAKE** using a fine-tuned BERT model."
)

# User Input
news_text = st.text_area("Enter News Text Here:", height=250)

# Predict Button
if st.button("Analyze News"):
    if not news_text.strip():
        st.warning("Please enter some text.")
        st.stop()

    st.info("Analyzing... please wait.")

    result = predict_fake_news(news_text)

    if result["status"] != "success":
        st.error("Error: " + result["message"])
        st.stop()

    # Output Section
    st.subheader("🔍 Prediction Result")

    st.success(f"**Prediction: {result['label']}**")
    st.write(f"Confidence Score: `{result['confidence']:.4f}`")

    # Probabilities
    st.subheader("📊 Probability Breakdown")
    st.write(result["probabilities"])
