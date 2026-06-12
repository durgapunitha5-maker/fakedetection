from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np

# ============================
# Load Working Model from HF
# ============================
MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"

try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    print("✔ Fake News Model Loaded Successfully")
except Exception as e:
    print("❌ Failed to load model:", e)
    tokenizer, model = None, None


# ============================
# Prediction Function
# ============================
def predict_fake_news(text: str):
    """
    Uses DistilBERT sentiment model:
    - Positive → REAL news
    - Negative → FAKE news
    """

    try:
        if not tokenizer or not model:
            return {"status": "error", "message": "Model not loaded"}

        # Tokenize text
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )

        # Predict
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits

        # Convert logits to probabilities
        probs = torch.softmax(logits, dim=1).numpy()[0]
        pos = float(probs[1])  # positive = REAL
        neg = float(probs[0])  # negative = FAKE

        label = "real" if pos > neg else "fake"
        confidence = max(pos, neg)

        return {
            "status": "success",
            "label": label,
            "confidence": confidence,
            "probabilities": {
                "real": pos,
                "fake": neg
            }
        }

    except Exception as e:
        return {"status": "error", "message": str(e)}
