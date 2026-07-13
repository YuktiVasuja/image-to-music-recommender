"""
app.py

Streamlit demo for Image2Playlist.

Flow:
  Photo -> VGG16 features -> KNN retrieves the top-k visually similar
        reference photos (actual images, not just labels)
        -> Gemini Vision looks at the user's photo AND those reference
        photos together -> Gemini outputs mood, energy, genres, explanation
        -> Last.fm tag-based search using that output

Run: streamlit run app.py
"""

import streamlit as st
from PIL import Image
from dotenv import load_dotenv

# reads .env in the project root and loads keys like GEMINI_API_KEY
# and LASTFM_API_KEY into the environment, so os.environ[...] calls
# elsewhere still work
load_dotenv()

from retriever import load_retriever, get_similar_references
from gemini_vibe import get_vibe_from_gemini
from recommender import recommend_songs

st.set_page_config(page_title="Image2Playlist", page_icon="🎵")

st.title("🎵 Image2Playlist")
st.write(
    "Upload a photo of yourself, your pet, a place, food, anything — "
    "I'll figure out its vibe and suggest songs that match it."
)


@st.cache_resource
def get_retriever():
    return load_retriever()


try:
    knn_model, label_encoder, image_paths = get_retriever()
except FileNotFoundError:
    st.error("No trained model found. Run train_model.py first to create the files in models/.")
    st.stop()

uploaded_file = st.file_uploader(
    "Upload a photo",
    type=["jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif", "gif"],
)
# uploaded_file = st.file_uploader("Upload a photo", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    st.image(uploaded_file, caption="Your photo", width=300)

    # Gemini and keras both need a file path, so save the upload once
    temp_path = "temp_upload.jpg"
    Image.open(uploaded_file).convert("RGB").save(temp_path)

    with st.spinner("Finding visually similar reference photos..."):
        similar_references = get_similar_references(
            knn_model, label_encoder, image_paths, temp_path, k=5
        )

    with st.spinner("Asking Gemini to describe the vibe..."):
        try:
            vibe_info = get_vibe_from_gemini(temp_path, similar_references)
        except Exception as e:
            st.error(f"Gemini couldn't analyze this photo: {e}")
            st.stop()

    st.subheader(f"Detected mood: **{vibe_info['mood'].title()}**")
    st.caption(f"Energy: {vibe_info['energy'].title()}  •  Genres: {', '.join(vibe_info['genres'])}")
    st.write(f"💬 {vibe_info['explanation']}")

    with st.expander("How did we get this? (retrieval context)"):
        st.write(
            "Gemini was shown these visually similar reference photos "
            "alongside your photo, and used them as supporting context:"
        )
        cols = st.columns(len(similar_references))
        for col, (ref_path, ref_label) in zip(cols, similar_references):
            with col:
                st.image(ref_path, caption=ref_label, width=160)

    with st.spinner("Finding songs..."):
        try:
            tracks = recommend_songs(vibe_info)
        except Exception as e:
            st.error(f"Couldn't reach Last.fm: {e}")
            tracks = []

    if tracks:
        st.subheader("Recommended songs")
        for track in tracks:
            col1, col2 = st.columns([1, 3])
            with col1:
                if track["album_art"]:
                    st.image(track["album_art"], width=80)
            with col2:
                st.markdown(f"**{track['name']}** by {track['artist']}")
                if track["url"]:
                    st.markdown(f"[Open on Last.fm]({track['url']})")
    else:
        st.warning("No songs found for this vibe right now, try again in a bit.")
