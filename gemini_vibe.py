"""
gemini_vibe.py

Sends the uploaded photo AND the actual top-k reference images
retrieved by KNN (see retriever.py) to Gemini, and asks it to
describe the photo's vibe in a structured, search-friendly way.

Upgrade from the label-only version: instead of just telling Gemini
"similar photos were labeled calm, calm, chill", we now attach the
actual reference photos too, so Gemini can visually compare them to
the user's photo itself instead of trusting a text label blindly.

Needs GEMINI_API_KEY set in your .env file (see .env.example).
Get a free key at https://aistudio.google.com/apikey
"""

import os
import json
from typing import List

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel

# safety net in case this module is imported somewhere that hasn't
# already called load_dotenv() itself (app.py does this too)
load_dotenv()

MODEL_NAME = "gemini-3.5-flash"

# A fixed list of genre-style words so Gemini's output stays
# consistent and usable as a search term. Expand this list if you
# want a wider range of songs.
ALLOWED_GENRES = [
    "pop", "acoustic", "chill", "lo-fi", "hip-hop", "r&b", "indie",
    "electronic", "classical", "jazz", "rock", "ambient", "folk",
    "dance", "k-pop", "latin", "metal", "blues", "soul", "reggae",
]


class VibeResult(BaseModel):
    """Defines the exact shape Gemini's answer must take. Passing this
    as response_schema forces the API to only ever return valid JSON
    matching this structure - it's a hard constraint, not just a
    prompt suggestion, which is what actually fixes the intermittent
    "Expecting ',' delimiter" JSON parsing errors we used to get."""
    mood: str
    energy: str
    genres: List[str]
    explanation: str


def _build_intro_prompt():
    return f"""You are helping a music recommendation app decide the mood of a
user's photo.

You will be shown two things:
1. The user's own uploaded photo.
2. A handful of reference photos found by a visual-similarity search
   (KNN) in our dataset, each labeled with the vibe it was grouped
   under. These are supporting context, not ground truth - trust what
   you actually see in the user's photo more than these labels, and
   feel free to disagree with them if the photo doesn't really match.

The user's photo could be a selfie, a pet, a landscape, food, travel,
or anything else - the reference photos are just a starting hint.
"""


def _build_closing_prompt():
    return f"""Now that you've seen the user's photo and the reference photos,
describe its vibe as:
- mood: one or two words for the overall mood/vibe (your own words, not
  restricted to a fixed list)
- energy: exactly one of "low", "medium", or "high"
- genres: pick 1 to 3 genres, and ONLY use words from this exact list:
  {", ".join(ALLOWED_GENRES)}
- explanation: one short sentence on why this mood fits the photo
"""


def get_vibe_from_gemini(img_path, similar_references):
    """similar_references is a list of (reference_image_path, vibe_label)
    tuples, as returned by retriever.get_similar_references()."""
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    contents = [_build_intro_prompt(), "User's photo:", Image.open(img_path)]

    for ref_path, ref_label in similar_references:
        try:
            contents.append(f"Reference photo (labeled '{ref_label}'):")
            contents.append(Image.open(ref_path))
        except Exception as e:
            # if a reference image is missing/corrupt, just skip it
            # instead of failing the whole request
            print(f"  could not load reference image {ref_path}: {e}")

    contents.append(_build_closing_prompt())

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=VibeResult,
        ),
    )

    # response.parsed is already a validated VibeResult instance when
    # response_schema is set, but we fall back to manually parsing
    # response.text if that ever comes back empty, just to be safe
    if response.parsed is not None:
        result = response.parsed.model_dump()
    else:
        result = json.loads(response.text)

    # safety net in case Gemini ever returns a genre outside our list
    valid_genres = [g for g in result.get("genres", []) if g in ALLOWED_GENRES]
    result["genres"] = valid_genres or ["pop"]

    return result
