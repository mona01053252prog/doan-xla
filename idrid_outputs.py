"""Save report-ready visualizations of IDRiD2 ground-truth annotations."""

import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def save_idrid_visualizations(item, label, label_name, output_dir):
    """Save source image, ground-truth mask, overlay, and a comparison figure."""
    mask = item["masks"].get(label)
    if mask is None:
        raise ValueError(f"No IDRiD2 ground truth is available for {item['id']} {label}")

    rgb = np.asarray(item["rgb"], dtype=np.uint8)
    mask = np.asarray(mask, dtype=bool)
    if rgb.shape[:2] != mask.shape:
        raise ValueError("IDRiD2 image and ground-truth mask dimensions do not match")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{item['id']}_{label}"
    original_path = output_dir / f"{stem}_original.jpg"
    ground_truth_path = output_dir / f"{stem}_ground_truth.png"
    overlay_path = output_dir / f"{stem}_overlay.jpg"
    figure_path = output_dir / f"{stem}_figure.jpg"

    source_path = item.get("image_path")
    if source_path is not None:
        shutil.copyfile(source_path, original_path)
    else:
        Image.fromarray(rgb).save(original_path, quality=95, subsampling=0)

    ground_truth = mask.astype(np.uint8) * 255
    Image.fromarray(ground_truth).save(ground_truth_path)

    overlay = rgb.astype(np.float32)
    overlay[mask] = overlay[mask] * 0.4 + np.array([255, 40, 40]) * 0.6
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(overlay_path, quality=95, subsampling=0)

    panels = [
        (Image.fromarray(rgb), "Original image"),
        (Image.fromarray(ground_truth).convert("RGB"), f"Ground truth: {label}"),
        (Image.fromarray(overlay), f"Overlay: {label}"),
    ]
    tile_width = 800
    tile_height = round(rgb.shape[0] * tile_width / rgb.shape[1])
    heading_height = 42
    figure = Image.new(
        "RGB", (tile_width * len(panels), tile_height + heading_height), "white"
    )
    draw = ImageDraw.Draw(figure)
    for index, (panel, heading) in enumerate(panels):
        panel = panel.resize((tile_width, tile_height), Image.Resampling.LANCZOS)
        x = index * tile_width
        draw.text((x + 12, 12), heading, fill="black")
        figure.paste(panel, (x, heading_height))
    figure.save(figure_path, quality=94, subsampling=0)

    return {
        "original": original_path,
        "ground_truth": ground_truth_path,
        "overlay": overlay_path,
        "figure": figure_path,
        "label_name": label_name,
    }


def save_idrid_prediction_visualizations(
    item, label, label_name, prediction, output_dir
):
    """Save report-ready views of a model prediction, distinct from ground truth."""
    rgb = np.asarray(item["rgb"], dtype=np.uint8)
    prediction = np.asarray(prediction, dtype=bool)
    if rgb.shape[:2] != prediction.shape:
        raise ValueError("IDRiD2 image and predicted mask dimensions do not match")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{item['id']}_{label}_prediction"
    original_path = output_dir / f"{stem}_original.jpg"
    prediction_path = output_dir / f"{stem}_mask.png"
    overlay_path = output_dir / f"{stem}_overlay.jpg"
    figure_path = output_dir / f"{stem}_figure.jpg"

    source_path = item.get("image_path")
    if source_path is not None:
        shutil.copyfile(source_path, original_path)
    else:
        Image.fromarray(rgb).save(original_path, quality=95, subsampling=0)

    prediction_image = prediction.astype(np.uint8) * 255
    Image.fromarray(prediction_image).save(prediction_path)
    overlay = rgb.astype(np.float32)
    overlay[prediction] = (
        overlay[prediction] * 0.4 + np.array([255, 40, 40]) * 0.6
    )
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    Image.fromarray(overlay).save(overlay_path, quality=95, subsampling=0)

    panels = [
        (Image.fromarray(rgb), "Original image"),
        (Image.fromarray(prediction_image).convert("RGB"), f"Model prediction: {label}"),
        (Image.fromarray(overlay), f"Prediction overlay: {label}"),
    ]
    tile_width = 800
    tile_height = round(rgb.shape[0] * tile_width / rgb.shape[1])
    heading_height = 42
    figure = Image.new(
        "RGB", (tile_width * len(panels), tile_height + heading_height), "white"
    )
    draw = ImageDraw.Draw(figure)
    for index, (panel, heading) in enumerate(panels):
        panel = panel.resize((tile_width, tile_height), Image.Resampling.LANCZOS)
        x = index * tile_width
        draw.text((x + 12, 12), heading, fill="black")
        figure.paste(panel, (x, heading_height))
    figure.save(figure_path, quality=94, subsampling=0)

    return {
        "original": original_path,
        "prediction": prediction_path,
        "overlay": overlay_path,
        "figure": figure_path,
        "label_name": label_name,
    }
