
import cv2
import numpy as np
import pandas as pd
import joblib
import json
import time

from pathlib import Path

from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import GroupShuffleSplit

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from modules.features import extract_all_features
from modules.ranking import spectral_features


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"

MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "blur_classifier.pkl"

METRICS_PATH = MODEL_DIR / "model_metrics.json"

FEATURES_PATH = MODEL_DIR / "feature_importance.csv"

IMAGE_SIZE = (256, 256)

CLASSES = [
    "sharp",
    "gaussian_blur",
    "motion_blur"
]

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==========================================
# LOAD DATASET AND EXTRACT FEATURES
# ==========================================

def load_dataset():

    feature_rows = []
    labels = []
    groups = []

    total = 0

    for label in CLASSES:

        folder = DATASET_DIR / label

        if not folder.exists():

            raise FileNotFoundError(
                f"Dataset folder not found: {folder}"
            )

        files = sorted(folder.glob("*.png"))

        print(
            f"\nProcessing {label}: "
            f"{len(files)} images"
        )

        for index, file in enumerate(files, 1):

            image = cv2.imdecode(
                np.fromfile(
                    str(file),
                    dtype=np.uint8
                ),
                cv2.IMREAD_COLOR
            )

            if image is None:

                print(f"Skipped: {file.name}")
                continue

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )

            image = cv2.resize(
                image,
                IMAGE_SIZE,
                interpolation=cv2.INTER_AREA
            )

            features = extract_all_features(
                image
            )

            features.update(spectral_features(image))
            feature_rows.append(features)

            labels.append(label)

            # Keep related sharp and blurred
            # versions in the same dataset split

            groups.append(file.stem)

            total += 1

            print(
                f"[{index}/{len(files)}] "
                f"{file.name}"
            )

    if not feature_rows:

        raise ValueError(
            "No training images found."
        )

    X = pd.DataFrame(feature_rows)

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    ).fillna(0)

    y = np.array(labels)

    groups = np.array(groups)

    print(f"\nTotal images: {total}")

    print(f"Total features: {X.shape[1]}")

    return X, y, groups


# ==========================================
# TRAIN MACHINE LEARNING MODEL
# ==========================================

def train_model():

    print("=" * 60)

    print("AI BLUR CLASSIFICATION MODEL TRAINING")

    print("=" * 60)

    # Load dataset

    extraction_start = time.perf_counter()

    X, y, groups = load_dataset()

    extraction_time = (
        time.perf_counter() - extraction_start
    )

    # Split dataset without data leakage

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_indices]

    X_test = X.iloc[test_indices]

    y_train = y[train_indices]

    y_test = y[test_indices]

    print("\nDataset Split")

    print(f"Training samples: {len(X_train)}")

    print(f"Testing samples : {len(X_test)}")

    # Create Random Forest model

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    print("\nTraining Random Forest model...")

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = (
        time.perf_counter() - start
    )

    # Predict testing dataset

    prediction_start = time.perf_counter()

    y_pred = model.predict(X_test)

    prediction_time = (
        time.perf_counter() - prediction_start
    )

    # Calculate evaluation metrics

    accuracy = accuracy_score(
        y_test, y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        y_pred,
        labels=CLASSES
    )

    report = classification_report(
        y_test,
        y_pred,
        labels=CLASSES,
        output_dict=True,
        zero_division=0
    )

    # Display results

    print("\n" + "=" * 60)

    print("MODEL PERFORMANCE")

    print("=" * 60)

    print(f"Accuracy  : {accuracy * 100:.2f}%")

    print(f"Precision : {precision * 100:.2f}%")

    print(f"Recall    : {recall * 100:.2f}%")

    print(f"F1 Score  : {f1 * 100:.2f}%")

    print(
        f"Training Time: "
        f"{training_time:.2f} seconds"
    )

    print("\nClassification Report:\n")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=CLASSES,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(matrix)

    # Save trained model

    model_data = {
        "model": model,
        "feature_names": X.columns.tolist(),
        "classes": model.classes_.tolist(),
        "image_size": IMAGE_SIZE
    }

    joblib.dump(
        model_data,
        MODEL_PATH,
        compress=3
    )

    # Save performance metrics

    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "training_time": float(training_time),
        "feature_extraction_time": float(
            extraction_time
        ),
        "prediction_time": float(prediction_time),
        "total_images": len(X),
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "total_features": X.shape[1],
        "classes": CLASSES,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # Save feature importance

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    importance.to_csv(
        FEATURES_PATH,
        index=False
    )

    print("\nTop 10 Important Features:")

    print(
        importance.head(10).to_string(
            index=False
        )
    )

    print("\n" + "=" * 60)

    print("MODEL TRAINING COMPLETED")

    print("=" * 60)

    print(f"Model saved: {MODEL_PATH}")

    print(f"Metrics saved: {METRICS_PATH}")

    print(f"Features saved: {FEATURES_PATH}")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    train_model()
