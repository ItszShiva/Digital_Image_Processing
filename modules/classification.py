
import cv2
import numpy as np
import pandas as pd
import joblib
import json
import time

from pathlib import Path
from functools import lru_cache

from modules.features import extract_all_features


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "blur_classifier.pkl"

METRICS_PATH = MODEL_DIR / "model_metrics.json"

FEATURES_PATH = MODEL_DIR / "feature_importance.csv"


CLASS_NAMES = {
    "sharp": "Sharp Image",
    "gaussian_blur": "Gaussian Blur",
    "motion_blur": "Motion Blur"
}


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

@lru_cache(maxsize=1)
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            "Trained model not found. "
            "Run train_model.py first."
        )

    model_data = joblib.load(MODEL_PATH)

    return model_data


# ==========================================
# CHECK MODEL AVAILABILITY
# ==========================================

def is_model_available():

    return MODEL_PATH.exists()


# ==========================================
# PREPROCESS INPUT IMAGE
# ==========================================

def preprocess_image(image, image_size):

    if image is None:

        raise ValueError("Input image is empty.")

    if image.ndim == 2:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2RGB
        )

    elif image.ndim == 3 and image.shape[2] == 4:

        image = cv2.cvtColor(
            image,
            cv2.COLOR_RGBA2RGB
        )

    image = cv2.resize(
        image,
        tuple(image_size),
        interpolation=cv2.INTER_AREA
    )

    return image


# ==========================================
# PREDICT IMAGE BLUR TYPE
# ==========================================

def predict_blur(image):

    start = time.perf_counter()

    model_data = load_model()

    model = model_data["model"]

    feature_names = model_data["feature_names"]

    image_size = model_data.get(
        "image_size",
        (256, 256)
    )

    processed = preprocess_image(
        image,
        image_size
    )

    features = extract_all_features(
        processed
    )

    if "fit_difference" in feature_names:
        from modules.ranking import spectral_features
        features.update(spectral_features(processed))

    missing = [
        name for name in feature_names
        if name not in features
    ]

    if missing:

        raise ValueError(
            f"Missing model features: {missing}"
        )

    feature_df = pd.DataFrame(
        [features]
    )

    feature_df = feature_df.reindex(
        columns=feature_names
    )

    feature_df = feature_df.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    prediction = model.predict(
        feature_df
    )[0]

    probabilities = model.predict_proba(
        feature_df
    )[0]

    probability_results = {}

    for label, probability in zip(
        model.classes_,
        probabilities
    ):

        display_name = CLASS_NAMES.get(
            label,
            label
        )

        probability_results[display_name] = (
            float(probability) * 100
        )

    confidence = float(
        np.max(probabilities)
    ) * 100

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    result = {
        "prediction": str(prediction),
        "display_name": CLASS_NAMES.get(
            prediction,
            prediction
        ),
        "confidence": confidence,
        "probabilities": probability_results,
        "processing_time": elapsed,
        "features": features
    }

    return result


# ==========================================
# LOAD MODEL PERFORMANCE METRICS
# ==========================================

def load_model_metrics():

    if not METRICS_PATH.exists():

        return None

    with open(
        METRICS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metrics = json.load(file)

    return metrics


# ==========================================
# LOAD FEATURE IMPORTANCE
# ==========================================

def load_feature_importance():

    if not FEATURES_PATH.exists():

        return None

    return pd.read_csv(FEATURES_PATH)


# ==========================================
# RESTORATION RECOMMENDATION
# ==========================================

def recommend_restoration(prediction):

    recommendations = {
        "sharp": (
            "The image is classified as sharp. "
            "No major restoration is required."
        ),

        "gaussian_blur": (
            "Gaussian blur detected. "
            "Try Wiener deconvolution or "
            "Richardson-Lucy restoration."
        ),

        "motion_blur": (
            "Motion blur detected. "
            "Try motion-kernel deconvolution "
            "with an appropriate blur angle "
            "and kernel length."
        )
    }

    return recommendations.get(
        prediction,
        "Manual image analysis is recommended."
    )
