"""Pixel-sampled random-forest baselines for IDRiD2 lesion segmentation."""

from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier

from idrid_models import lesion_metrics, lesion_pixel_features


LESION_LABELS = ("MA", "HE", "EX", "SE")
MAX_SIDE = 1024
MAX_POSITIVE_SAMPLES_PER_IMAGE = 500
MAX_NEGATIVE_SAMPLES_PER_IMAGE = 1500
RANDOM_STATE = 42


def _read_scaled_item(metadata, max_side=MAX_SIDE):
    with Image.open(metadata["image_path"]) as source:
        rgb = np.asarray(source.convert("RGB"))
    height, width = rgb.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    size = (round(width * scale), round(height * scale))
    if scale < 1.0:
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)

    masks = {}
    for label, path in metadata["mask_paths"].items():
        if path is None:
            masks[label] = None
            continue
        with Image.open(path) as source:
            mask = np.asarray(source.convert("L")) > 0
        if mask.shape != (height, width):
            raise ValueError(f"Image and lesion mask dimensions differ: {path}")
        if scale < 1.0:
            mask = cv2.resize(
                mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST
            ) > 0
        masks[label] = mask

    fov = np.max(rgb, axis=2) > 8
    return rgb, masks, fov


def collect_pixel_samples(
    items,
    max_side=MAX_SIDE,
    positive_limit=MAX_POSITIVE_SAMPLES_PER_IMAGE,
    negative_limit=MAX_NEGATIVE_SAMPLES_PER_IMAGE,
    random_state=RANDOM_STATE,
):
    """Collect balanced pixel samples; unavailable annotation files are skipped."""
    rng = np.random.default_rng(random_state)
    samples = {
        label: {"features": [], "targets": [], "annotated_images": 0}
        for label in LESION_LABELS
    }

    for index, metadata in enumerate(items, start=1):
        rgb, masks, fov = _read_scaled_item(metadata, max_side)
        feature_map = lesion_pixel_features(rgb)
        for label in LESION_LABELS:
            mask = masks[label]
            if mask is None:
                continue
            samples[label]["annotated_images"] += 1
            valid = fov
            positive_y, positive_x = np.where(mask & valid)
            negative_y, negative_x = np.where(~mask & valid)
            positive_count = min(len(positive_y), positive_limit)
            negative_count = min(len(negative_y), negative_limit)
            if positive_count == 0 or negative_count == 0:
                continue

            positive_indices = rng.choice(
                len(positive_y), positive_count, replace=False
            )
            negative_indices = rng.choice(
                len(negative_y), negative_count, replace=False
            )
            positive_features = feature_map[
                positive_y[positive_indices], positive_x[positive_indices]
            ]
            negative_features = feature_map[
                negative_y[negative_indices], negative_x[negative_indices]
            ]
            samples[label]["features"].append(
                np.concatenate([positive_features, negative_features], axis=0)
            )
            samples[label]["targets"].append(
                np.concatenate([
                    np.ones(positive_count, dtype=np.uint8),
                    np.zeros(negative_count, dtype=np.uint8),
                ])
            )
        print(
            f"Collected pixels from {index}/{len(items)}: {metadata['id']}",
            flush=True,
        )

    result = {}
    for label, values in samples.items():
        if not values["features"]:
            continue
        features = np.concatenate(values["features"]).astype(np.float32)
        targets = np.concatenate(values["targets"])
        if np.unique(targets).size != 2:
            raise ValueError(f"Need positive and negative pixels for {label}")
        result[label] = {
            "features": features,
            "targets": targets,
            "annotated_images": values["annotated_images"],
        }
    return result


def fit_lesion_models(samples, jobs=-1):
    """Fit one class-balanced RF detector for each available lesion label."""
    models = {}
    for label, values in samples.items():
        model = RandomForestClassifier(
            n_estimators=60,
            max_depth=16,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=jobs,
            random_state=RANDOM_STATE,
        )
        model.fit(values["features"], values["targets"])
        models[label] = model
        print(
            f"Fitted {label}: {len(values['targets'])} pixels, "
            f"{values['annotated_images']} annotated training images",
            flush=True,
        )
    return models


def predict_lesion_mask(model, rgb, max_side=MAX_SIDE, threshold=0.5):
    """Predict a lesion mask on a resized image using bounded row batches."""
    rgb = np.asarray(rgb, dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image with shape (height, width, 3)")
    original_height, original_width = rgb.shape[:2]
    scale = min(1.0, max_side / max(original_height, original_width))
    size = (round(original_width * scale), round(original_height * scale))
    resized = (
        cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
        if scale < 1.0 else rgb
    )
    feature_map = lesion_pixel_features(resized)
    height, width = resized.shape[:2]
    prediction = np.zeros((height, width), dtype=bool)
    positive_index = int(np.flatnonzero(model.classes_ == 1)[0])
    row_batch = max(1, 200_000 // width)
    for y0 in range(0, height, row_batch):
        y1 = min(height, y0 + row_batch)
        features = feature_map[y0:y1].reshape(-1, feature_map.shape[2])
        probabilities = model.predict_proba(features)[:, positive_index]
        prediction[y0:y1] = probabilities.reshape(y1 - y0, width) >= threshold
    prediction &= np.max(resized, axis=2) > 8
    return prediction


def evaluate_lesion_models(models, items, max_side=MAX_SIDE):
    """Evaluate every model only where its ground-truth annotation exists."""
    per_image = []
    for index, metadata in enumerate(items, start=1):
        rgb, masks, fov = _read_scaled_item(metadata, max_side)
        for label in LESION_LABELS:
            if label not in models or masks[label] is None:
                continue
            prediction = predict_lesion_mask(models[label], rgb, max_side, 0.5)
            valid_truth = masks[label] & fov
            valid_prediction = prediction & fov
            per_image.append({
                "id": metadata["id"],
                "label": label,
                **lesion_metrics(valid_prediction, valid_truth),
            })
        print(f"Evaluated lesion test image {index}/{len(items)}: {metadata['id']}", flush=True)

    summary = {}
    for label in LESION_LABELS:
        rows = [row for row in per_image if row["label"] == label]
        if not rows:
            continue
        summary[label] = {
            key: float(np.nanmean([row[key] for row in rows]))
            for key in ("Dice", "IoU", "Sensitivity")
        }
        summary[label]["annotated_test_images"] = len(rows)
    return summary, per_image


def save_lesion_models(models, output_dir, max_side=MAX_SIDE):
    """Persist trained estimators and inference metadata."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for label, model in models.items():
        joblib.dump(
            {
                "label": label,
                "feature_version": 1,
                "max_side": max_side,
                "threshold": 0.5,
                "model": model,
            },
            output_dir / f"lesion_{label}.joblib",
        )


def load_lesion_model(path, expected_label=None):
    """Load a persisted lesion detector and validate its metadata."""
    artifact = joblib.load(path)
    if artifact.get("feature_version") != 1:
        raise ValueError(f"Unsupported IDRiD2 feature version in {path}")
    if expected_label is not None and artifact.get("label") != expected_label:
        raise ValueError(
            f"Expected {expected_label} model, found {artifact.get('label')} in {path}"
        )
    if "model" not in artifact or "max_side" not in artifact:
        raise ValueError(f"Incomplete IDRiD2 lesion model: {path}")
    return artifact
