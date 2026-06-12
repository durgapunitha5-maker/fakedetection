import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

def load_dataset():
    path = "data/text/raw/fake_news_dataset.csv"
    print(f"Using dataset: {os.path.abspath(path)}")
    df = pd.read_csv(path)

    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip().str.lower()

    # Convert text labels to numeric
    if not pd.api.types.is_numeric_dtype(df["label"]):
        df["label"] = df["label"].astype(str)
        df["label"] = df["label"].apply(lambda x: 1 if "true" in x.lower() or "real" in x.lower() else 0)

    print(f"Dataset after cleaning: {len(df)} rows")
    return df

def train_bert(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    print("Loading BERT model for embeddings...")
    model_name = "all-MiniLM-L6-v2"
    bert = SentenceTransformer(model_name)

    print("Encoding text with BERT (this may take a few minutes)...")
    X_train_emb = bert.encode(list(X_train), show_progress_bar=True)
    X_test_emb = bert.encode(list(X_test), show_progress_bar=True)

    clf = LogisticRegression(max_iter=200)
    clf.fit(X_train_emb, y_train)

    y_pred = clf.predict(X_test_emb)
    acc = accuracy_score(y_test, y_pred)
    print(f"BERT + Logistic Regression accuracy: {acc}")
    print(classification_report(y_test, y_pred))

    os.makedirs("models/text/bert_model", exist_ok=True)
    bert.save("models/text/bert_model")
    joblib.dump(clf, "models/text/bert_model/bert_logreg.pkl")
    print("✅ BERT + Logistic Regression model saved successfully!")

def main():
    df = load_dataset()
    if len(df) > 0:
        train_bert(df)
    else:
        print("❌ Dataset is empty. Please check your CSV file.")

if __name__ == "__main__":
    main()
