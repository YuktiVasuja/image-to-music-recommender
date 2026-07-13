"""
feature_extractor.py

Turns an image into a 512-number "fingerprint" (feature vector) using
VGG16, a CNN pretrained on ImageNet. We don't train this network
ourselves — we just use it as a general-purpose image describer and
build our own simple classifier (KNN) on top of it. This is called
transfer learning.
"""

import numpy as np
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.preprocessing import image

# Loaded once when this module is imported, then reused for every
# image (loading it again for every single photo would be very slow).
# include_top=False drops VGG16's original 1000-class ImageNet
# classifier since we don't need it. pooling="avg" turns the last
# feature map into a single 512-length vector instead of a 3D block.
_model = VGG16(weights="imagenet", include_top=False, pooling="avg")


def get_feature_vector(img_path):
    """Load an image from disk and return its 512-dim feature vector."""
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)

    features = _model.predict(img_array, verbose=0)
    return features.flatten()
