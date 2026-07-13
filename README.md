# 🎵 Image2Playlist

Image2Playlist is a multimodal music recommendation system that analyzes an uploaded image and recommends songs that match its overall vibe. The system combines computer vision, image retrieval, a multimodal large language model, and music recommendation to generate context-aware playlists.

Users can upload photos of people, pets, landscapes, food, or everyday scenes. The application identifies the image's mood, energy level, and suitable music genres before recommending songs along with an explanation of why they were selected.

---

# Features

- Upload any image through a Streamlit web interface
- Extract visual features using a pretrained VGG16 model
- Retrieve the most visually similar reference images using K-Nearest Neighbors (KNN)
- Use Gemini Vision to analyze the uploaded image together with retrieved reference images
- Predict:
  - Mood
  - Energy level
  - Music genres
  - Natural language explanation
- Recommend matching songs using the Last.fm API
- Display album artwork and Last.fm links for each recommendation

---

# System Architecture

```
                    User Image
                         │
                         ▼
             VGG16 Feature Extraction
                         │
                         ▼
          KNN Image Retrieval (Top-K Images)
                         │
                         ▼
      Retrieved Reference Images + User Image
                         │
                         ▼
                Gemini Vision Analysis
                         │
                         ▼
      Mood • Energy • Genres • Explanation
                         │
                         ▼
              Last.fm Music Recommendation
                         │
                         ▼
                Recommended Songs
```

---

# How It Works

The uploaded image is first converted into a high-dimensional feature vector using a pretrained VGG16 network. These feature embeddings are compared against a reference dataset using a K-Nearest Neighbors (KNN) model to retrieve the most visually similar images.

The uploaded image together with the retrieved reference images are then provided to Gemini Vision. Based on this visual context, Gemini predicts the image's overall mood, energy level, suitable music genres, and generates a short explanation describing the reasoning behind its prediction.

Finally, the predicted genres are used to query the Last.fm API, which returns songs matching the inferred vibe.

---

# Music Recommendation

The application uses the Last.fm API to retrieve songs that match the genres predicted by Gemini.

Each recommendation includes:

- Song title
- Artist
- Album artwork
- Last.fm track link

The API does not require OAuth authentication and provides an easy way to retrieve genre-based music recommendations.

---

# Reference Dataset

Since no publicly available dataset directly labels images by musical vibe, a custom reference dataset was created by combining two public Kaggle datasets.

| Vibe | Source Categories |
|------|-------------------|
| **Calm** | Mountain, Forest, Glacier |
| **Chill** | Sea |
| **Energetic** | Street, Buildings |
| **Joyful** | Person, Dog, Cat, Flower |

Datasets used:

- Intel Image Classification Dataset
- Natural Images Dataset

These categories are used only for retrieving visually similar reference images. Gemini analyzes both the uploaded image and the retrieved reference images before generating the final mood and genre predictions.

---

# Dataset Setup

1. Download both Kaggle datasets.

2. Extract them into the following folders:

```
data/raw/intel/
    buildings/
    forest/
    glacier/
    mountain/
    sea/
    street/

data/raw/natural_images/
    person/
    dog/
    cat/
    flower/
```

3. Build the reference dataset:

```bash
python build_vibe_dataset.py
```

---

# Installation

```bash
pip install -r requirements.txt
```

Build the dataset:

```bash
python build_vibe_dataset.py
```

Train the retrieval model:

```bash
python train_model.py
```

Create a `.env` file from `.env.example` and add your API keys:

```
GEMINI_API_KEY=YOUR_API_KEY
LASTFM_API_KEY=YOUR_API_KEY
```

Run the application:

```bash
streamlit run app.py
```
---

# Evaluation

The image retrieval model was evaluated using an **80/20 train-test split**. During training, the optimal value of **K** for the K-Nearest Neighbors classifier was selected using **5-fold cross-validation**.

The evaluation measures the performance of the retrieval component that supplies reference images to Gemini. Better retrieval quality provides stronger visual context, leading to more reliable mood and genre predictions.

## Retrieval Performance

| Metric | Score |
|--------|------:|
| **Test Accuracy** | **97.5%** |
| **Macro Precision** | **0.98** |
| **Macro Recall** | **0.98** |
| **Macro F1-score** | **0.97** |

### Classification Report

| Class | Precision | Recall | F1-score |
|------|---------:|------:|---------:|
| Calm | 0.95 | 0.98 | 0.97 |
| Chill | 0.97 | 0.97 | 0.97 |
| Energetic | 0.98 | 1.00 | 0.99 |
| Joyful | 1.00 | 0.95 | 0.97 |

The confusion matrix generated during evaluation is saved in:

```
results/confusion_matrix.png
```

The end-to-end recommendation quality depends on both the retrieved reference images and Gemini's multimodal reasoning. While the retrieval model can be evaluated quantitatively, the final recommendations are best assessed through qualitative testing on diverse real-world images.

---

# Project Structure

```
Image2Playlist/
│
├── app.py                       # Streamlit application
├── build_vibe_dataset.py        # Builds the reference dataset
├── feature_extractor.py         # VGG16 feature extraction
├── train_model.py               # Trains the KNN retrieval model
├── retriever.py                 # Retrieves top-k similar reference images
├── gemini_vibe.py               # Gemini Vision inference
├── recommender.py               # Last.fm song recommendation
│
├── data/
│   ├── raw/
│   └── vibe_dataset/
│
├── models/
│   ├── knn_model.pkl
│   ├── label_encoder.pkl
│   └── image_paths.pkl
│
├── results/
│   ├── confusion_matrix.png
│   ├── metrics.txt
│   └── demo_screenshot.png
│
├── requirements.txt
├── .env.example
└── README.md
```

---

# Known Limitations

- Recommendation quality depends on the diversity of the reference image dataset.
- Gemini responses may vary slightly across different runs.
- The application depends on external APIs (Gemini and Last.fm), which may occasionally experience rate limits or temporary service interruptions.
- Last.fm provides song metadata and links but does not offer playable audio previews.
- The current reference dataset contains four broad vibe categories and can be expanded to improve retrieval performance on more diverse images.

---

# Future Improvements

- Expand the reference dataset with additional image categories such as food, travel, architecture, and group photos.
- Replace VGG16 embeddings with CLIP embeddings for improved semantic image retrieval.
- Add support for audio previews through another music service.
- Cache Gemini responses for repeated or similar images to reduce latency and API usage.
- Collect user feedback to continuously improve recommendation quality.

---

# Tech Stack

- **Programming Language:** Python
- **Frontend:** Streamlit
- **Deep Learning:** TensorFlow, Keras (VGG16)
- **Machine Learning:** Scikit-learn (K-Nearest Neighbors)
- **Multimodal AI:** Google Gemini API
- **Music Recommendation:** Last.fm API
- **Environment Management:** python-dotenv
- **Data Processing:** NumPy, Pillow
- **Visualization:** Matplotlib, Seaborn

---

# Acknowledgements

This project uses the following open-source resources:

- Intel Image Classification Dataset
- Natural Images Dataset
- TensorFlow / Keras
- Scikit-learn
- Google Gemini API
- Last.fm API
- Streamlit

---


