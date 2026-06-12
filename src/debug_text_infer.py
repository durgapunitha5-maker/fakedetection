# debug_text_infer.py
"""
Diagnostic script for text fake-news model.

Usage:
    python debug_text_infer.py

Place this file in your project root and run inside your virtualenv.
"""

import os
import joblib
import numpy as np

# possible model paths (adjust if your filenames differ)
VEC_CANDIDATES = [
    "models/text/vectorizer.pkl",
    "models/text/tfidf_vectorizer.pkl",
    "models/text/tfidf_model_vectorizer.pkl",
    "models/text/vec.pkl",
]
TFIDF_CANDIDATES = [
    "models/text/tfidf_model.pkl",
    "models/text/tfidf_lr_model.pkl",
    "models/text/tfidf_model_v1.pkl",
    "models/text/tfidf.pkl",
]
SVM_CANDIDATES = [
    "models/text/svm_model.pkl",
    "models/text/tfidf_svm_model.pkl",
    "models/text/sbert_svm.pkl",
    "models/text/classical_clf.pkl",
]

def find_existing(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return None

def load_model_files():
    vec_path = find_existing(VEC_CANDIDATES)
    tfidf_path = find_existing(TFIDF_CANDIDATES)
    svm_path = find_existing(SVM_CANDIDATES)

    print("Found paths:")
    print("  vectorizer:", vec_path)
    print("  tfidf/model:", tfidf_path)
    print("  svm/classifier:", svm_path)
    print("")

    if vec_path is None:
        raise FileNotFoundError("Vectorizer not found. Check models/text/ for vectorizer file.")
    if tfidf_path is None:
        print("Warning: TF-IDF model not found (may be combined vectorizer + clf).")
    if svm_path is None:
        print("Warning: SVM / classical classifier not found.")

    vec = joblib.load(vec_path)
    clf = None
    try:
        if tfidf_path:
            clf = joblib.load(tfidf_path)
    except Exception as e:
        print("Could not load tfidf model:", e)
        clf = None

    # if tfidf model wasn't loaded, try classical clf path
    if clf is None and svm_path:
        try:
            clf = joblib.load(svm_path)
        except Exception as e:
            print("Could not load any classifier:", e)
            clf = None

    return vec, clf


def simple_preprocess(text):
    # must match preprocessing used during training (lowercase, strip)
    # if your training used other steps (remove punctuation, stemming), adapt here.
    return text.strip().lower()


def show_top_features_lr(clf, vectorizer, top_k=15):
    # only for linear classifiers (LogisticRegression, LinearSVC with coef_)
    if not hasattr(clf, "coef_"):
        print("Classifier has no coef_ attribute (can't show feature importances).")
        return

    try:
        feature_names = vectorizer.get_feature_names_out()
    except Exception:
        # older vectorizer
        feature_names = np.array(vectorizer.get_feature_names())

    coef = clf.coef_
    # many binary classifiers use shape (1, n_features)
    if coef.ndim == 1:
        coef = coef.reshape(1, -1)

    classes = clf.classes_
    print("Classifier classes (order):", classes)
    for i, cls in enumerate(classes):
        print(f"\nTop features for class {cls}:")
        # get indices sorted by coef for that class
        idx_desc = np.argsort(coef[i])[::-1]
        top = feature_names[idx_desc][:top_k]
        top_vals = coef[i][idx_desc][:top_k]
        for w, v in zip(top, top_vals):
            print(f"  {w:20s} {v:.4f}")

    # also show top negative features for the first class (helpful)
    print("\nTop features that push away from first class (most negative coef):")
    neg_idx = np.argsort(coef[0])[:top_k]
    for w, v in zip(feature_names[neg_idx], coef[0][neg_idx]):
        print(f"  {w:20s} {v:.4f}")


def main():
    vec, clf = load_model_files()

    # quick checks:
    try:
        vocab_size = len(vec.vocabulary_)
    except Exception:
        try:
            vocab_size = len(vec.get_feature_names_out())
        except Exception:
            vocab_size = "unknown"
    print("Vectorizer vocab size:", vocab_size)
    print("Vectorizer type:", type(vec))
    if clf is not None:
        print("Classifier type:", type(clf))
        if hasattr(clf, "classes_"):
            print("Classifier classes_:", clf.classes_)
        if hasattr(clf, "predict_proba"):
            print("Classifier supports predict_proba.")
        else:
            print("Classifier does NOT support predict_proba (probabilities may be unavailable).")
    else:
        print("No classifier loaded!")

    # ---- Samples to test ----
    samples = [
        "corona virus is spreading now in Tamilnadu",
        "Government launches new scheme to help farmers",
        "Whatsapp message claims onions cure COVID-19"
    ]
    print("\n--- Running predictions on sample texts ---")
    proc = [simple_preprocess(s) for s in samples]
    X = vec.transform(proc)

    if clf is None:
        print("No classifier to predict with. Exiting.")
        return

    # class order debug
    print("\nclf.classes_ (class label order):", clf.classes_)
    preds = clf.predict(X)
    print("Predictions:", preds)

    # probabilities (if available)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)
        for s, p, pred in zip(samples, probs, preds):
            top_idx = np.argmax(p)
            top_conf = p[top_idx]
            class_label = clf.classes_[top_idx]
            print(f"\nText: {s!r}")
            print(f"  Predicted class: {pred}  (mapped label: {class_label})")
            print(f"  Probabilities: {p}  top confidence {top_conf:.4f}")
    else:
        for s, pred in zip(samples, preds):
            print(f"\nText: {s!r}")
            print(f"  Predicted class: {pred}")

    # If classifier is linear, show influential features
    try:
        show_top_features_lr(clf, vec, top_k=20)
    except Exception as e:
        print("Error while showing top features:", e)

    # ---- Quick check: label inversion common cause ----
    print("\n--- Quick label-inversion check ---")
    # If model.classes_ == [1,0] then class '1' index 0 could be reported differently by predict
    print("If your model was trained with labels like 0=fake 1=real, but mapping used by app is reversed,")
    print("you may see 'real' for obviously fake sentences. Check clf.classes_ and your app label mapping.")

    # Provide simple interactive test
    while True:
        try:
            t = input("\nType a sentence to test (or press Enter to quit): ").strip()
        except KeyboardInterrupt:
            print("\nStopped.")
            break
        if t == "":
            break
        xp = vec.transform([simple_preprocess(t)])
        pred = clf.predict(xp)[0]
        out = {"pred": int(pred)}
        if hasattr(clf, "predict_proba"):
            p = clf.predict_proba(xp)[0]
            out["proba"] = list(map(float, p))
            out["mapped_class"] = int(clf.classes_[np.argmax(p)])
        print("Result:", out)

if __name__ == "__main__":
    main()
