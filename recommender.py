"""
recommender.py

Given Gemini's mood + genre output, searches Last.fm for matching
tracks using its tag-based lookup, and returns track name, artist,
a Last.fm URL, and album artwork where available.

Why Last.fm: Spotify now requires the developer's own account to
have Spotify Premium just to authenticate an app, which doesn't work
for a student project. Last.fm's API is free, needs only a simple API
key (no OAuth, no premium requirement - sign up at
https://www.last.fm/api/account/create), and has a tag system that
maps naturally onto "genre/mood -> songs", which is exactly what we
need here.

Needs LASTFM_API_KEY set in your .env file (see .env.example).
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

LASTFM_URL = "http://ws.audioscrobbler.com/2.0/"


def _get_api_key():
    return os.environ["LASTFM_API_KEY"]


def _best_image(image_list):
    """Last.fm returns a list of images from small to extralarge.
    Grab the largest one available, or None if the list is empty."""
    if not image_list:
        return None
    return image_list[-1].get("#text") or None


def _tracks_from_response(payload):
    tracks_raw = payload.get("tracks", {}).get("track", [])
    tracks = []
    for item in tracks_raw:
        tracks.append({
            "name": item.get("name", "Unknown title"),
            "artist": item.get("artist", {}).get("name", "Unknown artist"),
            "url": item.get("url"),
            "album_art": _best_image(item.get("image", [])),
        })
    return tracks


def _get_top_tracks_for_tag(tag, limit):
    params = {
        "method": "tag.gettoptracks",
        "tag": tag,
        "api_key": _get_api_key(),
        "format": "json",
        "limit": limit,
    }
    response = requests.get(LASTFM_URL, params=params, timeout=10)
    response.raise_for_status()
    return _tracks_from_response(response.json())


def recommend_songs(vibe_info, limit=5):
    """vibe_info is the dict returned by gemini_vibe.get_vibe_from_gemini,
    e.g. {"mood": "peaceful", "energy": "low", "genres": ["acoustic", "ambient"], ...}"""
    genres = vibe_info.get("genres", [])
    mood = vibe_info.get("mood", "")

    # try each Gemini-suggested genre as a Last.fm tag until one
    # returns results
    for tag in genres:
        tracks = _get_top_tracks_for_tag(tag, limit)
        if tracks:
            return tracks

    # fall back to the mood word itself as a tag
    if mood:
        tracks = _get_top_tracks_for_tag(mood, limit)
        if tracks:
            return tracks

    # last resort so the app never shows a blank screen
    return _get_top_tracks_for_tag("pop", limit)
