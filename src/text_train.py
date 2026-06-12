import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

def clean_text(text):
    """Simple text cleaning function"""
    if isinstance(text, str):
        text = text.lower().strip()
    else:
        text = ""
    return text

def load_dataset():
    """Load dataset from CSV"""
    csv_path = "data/text/raw/fake_news_dataset.csv"
    print(f"Using input file: {os.path.abspath(csv_path)}")

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["text", "label"])

    # Try to convert label to binary (0 = fake, 1 = real)
    # If not numeric, convert manually
    if not pd.api.types.is_numeric_dtype(df["label"]):
        df["label"] = df["label"].astype(str)
        df["label"] = df["label"].apply(lambda x: 1 if "true" in x.lower() or "real" in x.lower() else 0)

    df["text"] = df["text"].apply(clean_text)
    df = df[df["text"].str.strip() != ""]

    print(f"Dataset after cleaning: {len(df)} rows")
    return df

def train_and_save(df):
    """Train TF-IDF + Logistic Regression model"""
    X = df["text"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # TF-IDF feature extraction
    vectorizer = TfidfVectorizer(max_features=5000, stop_words="english")
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Train Logistic Regression model
    model = LogisticRegression(max_iter=200)
    model.fit(X_train_tfidf, y_train)

    # Evaluate model
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    print(f"Logistic Regression accuracy: {acc}")
    print(classification_report(y_test, y_pred))

    # Save models
    os.makedirs("models/text", exist_ok=True)
    joblib.dump(vectorizer, "models/text/vectorizer.pkl")
    joblib.dump(model, "models/text/tfidf_model.pkl")

    print("✅ TF-IDF model trained and saved successfully!")

def main():
    df = load_dataset()
    if len(df) > 0:
        train_and_save(df)
    else:
        print("❌ No data to train on. Check your CSV file.")

if __name__ == "__main__":
    main()
