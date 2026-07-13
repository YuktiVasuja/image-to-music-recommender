"""
build_vibe_dataset.py

We don't have a single "photo vibe" dataset lying around, so we build
one ourselves out of two public Kaggle datasets and group their
categories into 4 vibes that make sense for personal photos.

Before running this, download and unzip both datasets so the folders
below exist (see README for the exact Kaggle links):

    data/raw/intel/buildings/
    data/raw/intel/forest/
    data/raw/intel/glacier/
    data/raw/intel/mountain/
    data/raw/intel/sea/
    data/raw/intel/street/

    data/raw/natural_images/person/
    data/raw/natural_images/dog/
    data/raw/natural_images/cat/
    data/raw/natural_images/flower/

Then run:  python build_vibe_dataset.py
"""

import os
import shutil
import random

RAW_DIR = "data/raw"
OUT_DIR = "data/vibe_dataset"

# How many images we want per vibe. Kept small on purpose so feature
# extraction (VGG16 on CPU) doesn't take forever to run.
IMAGES_PER_VIBE = 300

# vibe name -> which (dataset, category) folders feed into it
VIBE_SOURCES = {
    "calm": [
        ("intel", "mountain"),
        ("intel", "forest"),
        ("intel", "glacier"),
    ],
    "chill": [
        ("intel", "sea"),
    ],
    "energetic": [
        ("intel", "street"),
        ("intel", "buildings"),
    ],
    "joyful": [
        ("natural_images", "person"),
        ("natural_images", "dog"),
        ("natural_images", "cat"),
        ("natural_images", "flower"),
    ],
}


def build():
    for vibe, sources in VIBE_SOURCES.items():
        vibe_folder = os.path.join(OUT_DIR, vibe)
        os.makedirs(vibe_folder, exist_ok=True)

        quota_per_source = IMAGES_PER_VIBE // len(sources)
        collected = 0

        for dataset_folder, category in sources:
            src_folder = os.path.join(RAW_DIR, dataset_folder, category)

            if not os.path.isdir(src_folder):
                print(f"[skip] Folder not found: {src_folder}")
                continue

            files = os.listdir(src_folder)
            random.shuffle(files)

            for filename in files[:quota_per_source]:
                src_path = os.path.join(src_folder, filename)
                # prefix with category so filenames from different
                # sources never clash inside the same vibe folder
                dst_path = os.path.join(vibe_folder, f"{category}_{filename}")
                shutil.copy(src_path, dst_path)
                collected += 1

        print(f"'{vibe}' vibe: {collected} images collected")


if __name__ == "__main__":
    build()
    print("\nDone. Vibe-labeled dataset is ready in data/vibe_dataset/")
