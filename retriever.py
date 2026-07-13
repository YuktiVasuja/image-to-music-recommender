"""
retriever.py

We already trained a KNN model in train_model.py. Here we reuse it,
but not as the final decision-maker - we just use it to find the k
most visually similar photos in our reference dataset and return
BOTH their vibe labels AND their actual file paths. Gemini gets to
look at these reference photos directly (not just their labels), the
same way a RAG system retrieves relevant documents before asking an
LLM to answer.
"""

import pickle

from feature_extractor import get_feature_vector

MODEL_DIR = "models"


def load_retriever():
    with open(f"{MODEL_DIR}/knn_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(f"{MODEL_DIR}/label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    with open(f"{MODEL_DIR}/image_paths.pkl", "rb") as f:
        image_paths = pickle.load(f)
    return model, label_encoder, image_paths


def get_similar_references(model, label_encoder, image_paths, img_path, k=5):
    """Returns a list of (reference_image_path, vibe_label) tuples for
    the k most visually similar photos in our reference dataset, e.g.
    [("data/vibe_dataset/calm/mountain_12.jpg", "calm"), ...]"""
    vector = get_feature_vector(img_path).reshape(1, -1)
    _, neighbor_indices = model.kneighbors(vector, n_neighbors=k)

    neighbor_encoded_labels = model._y[neighbor_indices[0]]
    neighbor_labels = label_encoder.inverse_transform(neighbor_encoded_labels)
    neighbor_paths = [image_paths[i] for i in neighbor_indices[0]]

    return list(zip(neighbor_paths, neighbor_labels))
