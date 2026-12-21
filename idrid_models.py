"""Baseline models and dataset readers for IDRiD2 disease grading."""

import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage.feature import hog
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


DR_GRADE_NAMES = {
    0: "Không có DR",
    1: "DR nhẹ",
    2: "DR vừa",
    3: "DR nặng",
    4: "DR tăng sinh",
}

EDMA_RISK_NAMES = {
    0: "Mức 0 theo nhãn IDRiD2",
    1: "Mức 1 theo nhãn IDRiD2",
    2: "Mức 2 theo nhãn IDRiD2",
}

TARGET_COLUMNS = {
    "grade": "Retinopathy grade",
    "edema_risk": "Risk of macular edema ",
}


def grading_paths(root, split):
    """Return image paths and integer labels for an official IDRiD2 split."""
    split_details = {
        "training": (
            "a. Training Set",
            "a. IDRiD_Disease Grading_Training Labels.csv",
        ),
        "test": (
            "b. Testing Set",
            "b. IDRiD_Disease Grading_Testing Labels.csv",
        ),
    }
    if split not in split_details:
        raise ValueError("IDRiD2 grading split must be 'training' or 'test'")

    image_folder, label_filename = split_details[split]
    task_root = Path(root) / "B. Disease Grading" / "B. Disease Grading"
    image_dir = task_root / "1. Original Images" / image_folder
    label_file = task_root / "2. Groundtruths" / label_filename
    if not label_file.is_file():
        raise FileNotFoundError(f"IDRiD2 grading labels not found: {label_file}")

    with label_file.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"IDRiD2 grading label file is empty: {label_file}")

    result = []
    seen = set()
    for row in rows:
        image_id = row["Image name"].strip()
        if image_id in seen:
            raise ValueError(f"Duplicate IDRiD2 grading ID: {image_id}")
        seen.add(image_id)
        image_path = image_dir / f"{image_id}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(f"Image for grading label not found: {image_path}")
        result.append({
            "id": image_id,
            "image_path": image_path,
            "grade": int(row[TARGET_COLUMNS["grade"]]),
            "edema_risk": int(row[TARGET_COLUMNS["edema_risk"]]),
        })

    image_ids = {path.stem for path in image_dir.glob("*.jpg")}
    label_ids = {item["id"] for item in result}
    if image_ids != label_ids:
        raise ValueError(
            f"IDRiD2 image/label mismatch in {split}: "
            f"{len(image_ids - label_ids)} unlabelled images, "
            f"{len(label_ids - image_ids)} missing images"
        )
    return result


def extract_grading_features(image_path, output_size=192):
    """Extract a compact HOG and color baseline descriptor from one fundus image."""
    with Image.open(image_path) as source:
        rgb = np.asarray(source.convert("RGB"))
    scale = min(1.0, 512 / max(rgb.shape[:2]))
    small_size = (round(rgb.shape[1] * scale), round(rgb.shape[0] * scale))
    small = cv2.resize(rgb, small_size, interpolation=cv2.INTER_AREA)
    valid = np.max(small, axis=2) > 8
    coordinates = cv2.findNonZero(valid.astype(np.uint8))
    if coordinates is None:
        raise ValueError(f"No visible retinal field found in {image_path}")
    x, y, width, height = cv2.boundingRect(coordinates)
    crop = small[y:y + height, x:x + width]
    if crop.size == 0:
        raise ValueError(f"Retinal field is empty in {image_path}")

    resized = cv2.resize(
        crop, (output_size, output_size), interpolation=cv2.INTER_AREA
    )
    green = resized[:, :, 1]
    enhanced_green = cv2.createCLAHE(
        clipLimit=2.0, tileGridSize=(8, 8)
    ).apply(green)
    shape_features = hog(
        enhanced_green,
        orientations=9,
        pixels_per_cell=(24, 24),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )

    color_features = []
    for channel in range(3):
        histogram, _ = np.histogram(
            resized[:, :, channel],
            bins=16,
            range=(0, 256),
            density=True,
        )
        color_features.extend(histogram.astype(np.float32))
        for grid_y in range(2):
            for grid_x in range(2):
                y0 = grid_y * output_size // 2
                y1 = (grid_y + 1) * output_size // 2
                x0 = grid_x * output_size // 2
                x1 = (grid_x + 1) * output_size // 2
                local_histogram, _ = np.histogram(
                    resized[y0:y1, x0:x1, channel],
                    bins=8,
                    range=(0, 256),
                    density=True,
                )
                color_features.extend(local_histogram.astype(np.float32))

    return np.concatenate(
        [shape_features.astype(np.float32), np.asarray(color_features, dtype=np.float32)]
    )


def make_grade_estimator(random_state=42):
    """Create an interpretable-to-evaluate, class-balanced classical baseline."""
    return make_pipeline(
        StandardScaler(),
        SGDClassifier(
            loss="log_loss",
            class_weight="balanced",
            random_state=random_state,
            max_iter=2000,
            tol=1e-3,
            early_stopping=True,
        ),
    )


def fit_grade_model(features, labels, random_state=42, jobs=-1):
    """Select the SGD regularization strength using training-only CV."""
    counts = np.bincount(labels)
    nonzero_counts = counts[counts > 0]
    folds = min(3, int(nonzero_counts.min()))
    if folds < 2:
        raise ValueError("Not enough samples per class for stratified validation")

    cv = StratifiedKFold(
        n_splits=folds, shuffle=True, random_state=random_state
    )
    search = GridSearchCV(
        make_grade_estimator(random_state),
        {
            "sgdclassifier__alpha": [0.0001, 0.001, 0.01],
        },
        scoring="f1_macro",
        cv=cv,
        n_jobs=jobs,
        refit=True,
        return_train_score=False,
    )
    search.fit(features, labels)
    return (
        search.best_estimator_,
        search.best_params_,
        float(search.best_score_),
    )


def grade_metrics(y_true, y_pred):
    """Return ordinal and class-balanced metrics for a fixed class-label range."""
    labels = np.arange(5)
    return {
        "macro_f1": float(f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "quadratic_weighted_kappa": float(
            cohen_kappa_score(y_true, y_pred, labels=labels, weights="quadratic")
        ),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
    }


def lesion_pixel_features(rgb):
    """Build per-pixel color and local-contrast features for lesion baselines."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3)")

    rgb_float = rgb.astype(np.float32) / 255.0
    red, green, blue = cv2.split(rgb_float)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 1:] = (lab[:, :, 1:] - 128.0) / 127.0

    green_local = green - cv2.GaussianBlur(
        green, (0, 0), sigmaX=3.0, sigmaY=3.0
    )
    red_local = red - cv2.GaussianBlur(
        red, (0, 0), sigmaX=3.0, sigmaY=3.0
    )
    green_wide = green - cv2.GaussianBlur(
        green, (0, 0), sigmaX=10.0, sigmaY=10.0
    )
    features = np.stack(
        [
            red,
            green,
            blue,
            red - green,
            lab[:, :, 1],
            lab[:, :, 2],
            green_local,
            red_local,
            green_wide,
        ],
        axis=-1,
    )
    return features


def lesion_metrics(prediction, ground_truth):
    """Compute overlap and sensitivity for a binary lesion mask."""
    prediction = np.asarray(prediction, dtype=bool)
    ground_truth = np.asarray(ground_truth, dtype=bool)
    if prediction.shape != ground_truth.shape:
        raise ValueError("Lesion prediction and ground truth shapes must match")

    tp = int(np.count_nonzero(prediction & ground_truth))
    fp = int(np.count_nonzero(prediction & ~ground_truth))
    fn = int(np.count_nonzero(~prediction & ground_truth))
    dice_denominator = 2 * tp + fp + fn
    union = tp + fp + fn
    positive = tp + fn
    return {
        "Dice": 2 * tp / dice_denominator if dice_denominator else float("nan"),
        "IoU": tp / union if union else float("nan"),
        "Sensitivity": tp / positive if positive else float("nan"),
    }
