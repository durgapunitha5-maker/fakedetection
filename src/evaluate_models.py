# evaluate_models.py
import os
import cv2
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score, confusion_matrix

# EDITABLE: model paths to test
MODEL_PATHS = {
    "deepfake": "models/video/deepfake_model.keras",
    "video_lstm": "models/video/video_lstm_cnn.h5"
}

# Where labeled videos live
EVAL_ROOT = "eval_videos"  # contains subfolders "real" and "fake"

# Parameters
FRAME_STRIDE = 5       # sample every Nth frame (smaller -> more frames)
USE_FACE_CROP = True   # if True use face crops (requires OpenCV haarcascade)
RESIZE = (224, 224)

# load face cascade
def get_face_cascade():
    return cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

cascade = get_face_cascade()

def extract_frames_for_model(video_path, stride=FRAME_STRIDE, use_face_crop=USE_FACE_CROP):
    cap = cv2.VideoCapture(video_path)
    frames = []
    i = 0
    while True:
        ret, f = cap.read()
        if not ret:
            break
        if i % stride == 0:
            if use_face_crop:
                gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
                faces = cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(50,50))
                if len(faces) > 0:
                    for (x,y,w,h) in faces:
                        crop = f[y:y+h, x:x+w]
                        frames.append(cv2.resize(crop, RESIZE))
                else:
                    frames.append(cv2.resize(f, RESIZE))
            else:
                frames.append(cv2.resize(f, RESIZE))
        i += 1
    cap.release()
    if len(frames) == 0:
        return None
    arr = np.array(frames).astype("float32") / 255.0
    return arr

def score_video(model, video_path):
    frames = extract_frames_for_model(video_path)
    if frames is None:
        return None
    preds = model.predict(frames, verbose=0)
    probs = np.array(preds).ravel()
    return {
        "frame_count": len(frames),
        "mean": float(np.mean(probs)),
        "median": float(np.median(probs)),
        "probs": probs
    }

def evaluate_model(model_name, model_path):
    print(f"\nEvaluating model {model_name} -> {model_path}")
    model = load_model(model_path)
    y_true = []
    y_scores = []
    file_list = []
    for label_name, label_val in [("real", 1), ("fake", 0)]:
        folder = Path(EVAL_ROOT) / label_name
        if not folder.exists():
            continue
        for file in sorted(folder.glob("*.*")):
            file_list.append((str(file), label_val))
    if len(file_list) == 0:
        print("No videos found in eval_videos/real or eval_videos/fake. Create them and retry.")
        return

    for path, lbl in file_list:
        res = score_video(model, path)
        if res is None:
            print("Skipped (no frames):", path)
            continue
        mean = res["mean"]
        y_true.append(lbl)
        y_scores.append(mean)
        print(f"{path} | true={lbl} | mean_prob={mean:.4f} | frames={res['frame_count']}")

    # metrics
    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    # If all same labels or scores degenerate, guard:
    try:
        auc = roc_auc_score(y_true, y_scores)
    except Exception as e:
        auc = None
    # compute best threshold by Youden's J (max TPR-FPR)
    fpr, tpr, th = roc_curve(y_true, y_scores)
    youdens = tpr - fpr
    best_idx = np.argmax(youdens)
    best_thresh = float(th[best_idx])
    preds_at_05 = (y_scores > 0.5).astype(int)
    acc05 = accuracy_score(y_true, preds_at_05)
    preds_best = (y_scores > best_thresh).astype(int)
    acc_best = accuracy_score(y_true, preds_best)
    cm_best = confusion_matrix(y_true, preds_best)

    print("\n=== SUMMARY ===")
    print("AUC:", auc)
    print("Accuracy @0.5:", acc05)
    print("Best threshold by Youden's J:", best_thresh)
    print("Accuracy @best_thresh:", acc_best)
    print("Confusion matrix @best_thresh:\n", cm_best)
    print("================\n")
    return {
        "model": model_name,
        "auc": auc,
        "acc_05": acc05,
        "best_thresh": best_thresh,
        "acc_best": acc_best,
        "cm_best": cm_best.tolist(),
        "scores": y_scores.tolist(),
        "y_true": y_true.tolist()
    }

if __name__ == "__main__":
    results = {}
    for name, path in MODEL_PATHS.items():
        if os.path.exists(path):
            results[name] = evaluate_model(name, path)
        else:
            print("Model not found:", path)
    print("Done. Paste the printed output here.")
