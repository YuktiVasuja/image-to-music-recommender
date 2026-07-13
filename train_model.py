"""
train_model.py

Extracts VGG16 features for every image in data/vibe_dataset/, trains
a KNN classifier on those features, and evaluates it on a held-out
test set.

Note on how this KNN model is used downstream: it's no longer the
final vibe decision-maker (Gemini is, see gemini_vibe.py). Instead we
reuse this same trained model purely for retrieval - given a new
photo, retriever.py asks it for the k most visually similar reference
photos, and their labels get passed to Gemini as context. The
accuracy/confusion matrix below tells us how good that underlying
visual-similarity search actually is, which is worth knowing even
though Gemini makes the final call.

Run: python train_model.py
"""

import os
import pickle

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from feature_extractor import get_feature_vector

DATASET_DIR = "data/vibe_dataset"
MODEL_DIR = "models"
RESULTS_DIR = "results"


def load_dataset():
    """Walks through data/vibe_dataset/<vibe>/*.jpg and extracts a
    feature vector for every image. Also keeps each image's file path,
    so later we can not only say "this vibe" but also hand Gemini the
    actual reference photo."""
    features, labels, paths = [], [], []

    for vibe in sorted(os.listdir(DATASET_DIR)):
        vibe_folder = os.path.join(DATASET_DIR, vibe)
        if not os.path.isdir(vibe_folder):
            continue

        print(f"Extracting features for '{vibe}'...")
        for filename in os.listdir(vibe_folder):
            img_path = os.path.join(vibe_folder, filename)
            try:
                vector = get_feature_vector(img_path)
                features.append(vector)
                labels.append(vibe)
                paths.append(img_path)
            except Exception as e:
                # a handful of corrupt/unreadable images is normal in
                # scraped datasets, just skip them instead of crashing
                print(f"  could not process {filename}: {e}")

    return np.array(features), np.array(labels), np.array(paths)


def find_best_k(X_train, y_train):
    """Try a few k values with 5-fold cross-validation and keep the
    best one, instead of just guessing k=5."""
    best_k, best_score = 3, 0
    for k in [3, 5, 7, 9]:
        score = cross_val_score(
            KNeighborsClassifier(n_neighbors=k), X_train, y_train, cv=5
        ).mean()
        print(f"  k={k} -> cross-val accuracy = {score:.3f}")
        if score > best_score:
            best_k, best_score = k, score
    return best_k


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Step 1: loading dataset and extracting features")
    X, y, paths = load_dataset()
    print(f"Total usable images: {len(X)}\n")

    if len(X) == 0:
        print("No images found in data/vibe_dataset/. "
              "Run build_vibe_dataset.py first.")
        return

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test, paths_train, paths_test = train_test_split(
        X, y_encoded, paths, test_size=0.2, random_state=42, stratify=y_encoded
    )

    print("Step 2: picking the best k for KNN")
    best_k = find_best_k(X_train, y_train)
    print(f"Best k = {best_k}\n")

    print("Step 3: training final model")
    model = KNeighborsClassifier(n_neighbors=best_k)
    model.fit(X_train, y_train)

    print("Step 4: evaluating on held-out test set")
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Test accuracy: {acc:.3f}\n")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # confusion matrix, saved as an image for the README
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=le.classes_, yticklabels=le.classes_,
    )
    plt.xlabel("Predicted vibe")
    plt.ylabel("Actual vibe")
    plt.title(f"Confusion Matrix (k={best_k}, accuracy={acc:.2f})")
    plt.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    print(f"Saved confusion matrix to {cm_path}")

    with open(os.path.join(RESULTS_DIR, "metrics.txt"), "w") as f:
        f.write(f"Best k: {best_k}\n")
        f.write(f"Test accuracy: {acc:.3f}\n\n")
        f.write(classification_report(y_test, y_pred, target_names=le.classes_))

    # KNN needs its training data at inference time, so saving the
    # model with pickle is enough — no separate features file needed.
    # We DO also save the training image paths, in the same order as
    # the model's training data, so retriever.py can turn a neighbor
    # index into an actual image file later.
    with open(os.path.join(MODEL_DIR, "knn_model.pkl"), "wb") as f:
        pickle.dump(model, f)
    with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
        pickle.dump(le, f)
    with open(os.path.join(MODEL_DIR, "image_paths.pkl"), "wb") as f:
        pickle.dump(list(paths_train), f)

    print("\nModel + label encoder + image paths saved to models/")


if __name__ == "__main__":
    main()
