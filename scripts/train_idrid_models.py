"""Train and evaluate baseline DR grading and lesion models on IDRiD2."""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix

from retina.data.prep import list_idrid_segmentation
from retina.idrid.lesion_model import (
    LESION_LABELS,
    collect_pixel_samples,
    evaluate_lesion_models,
    fit_lesion_models,
    save_lesion_models,
)
from retina.idrid.models import (
    TARGET_COLUMNS,
    extract_grading_features,
    fit_grade_model,
    grade_metrics,
    grading_paths,
)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _train_grading(root, output_dir, jobs):
    train_items = grading_paths(root, "training")
    test_items = grading_paths(root, "test")
    print(f"Extracting grading features from {len(train_items)} train images")
    train_features = np.stack([
        extract_grading_features(item["image_path"]) for item in train_items
    ])
    print(f"Extracting grading features from {len(test_items)} held-out test images")
    test_features = np.stack([
        extract_grading_features(item["image_path"]) for item in test_items
    ])

    model_dir = output_dir / "models"
    report_dir = output_dir / "evaluation"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    for target in ("grade", "edema_risk"):
        column = TARGET_COLUMNS[target]
        y_train = np.asarray([item[target] for item in train_items], dtype=np.int64)
        y_test = np.asarray([item[target] for item in test_items], dtype=np.int64)
        model, best_params, cv_macro_f1 = fit_grade_model(
            train_features, y_train, jobs=jobs
        )
        predictions = model.predict(test_features).astype(int)
        probabilities = model.predict_proba(test_features)
        classes = model.named_steps["sgdclassifier"].classes_
        metrics = grade_metrics(y_test, predictions)
        metrics.update({
            "target_column": column.strip(),
            "cv_macro_f1_train_only": cv_macro_f1,
            "best_params": best_params,
            "train_images": len(train_items),
            "held_out_test_images": len(test_items),
            "test_confusion_matrix_labels_0_to_4": (
                confusion_matrix(y_test, predictions, labels=np.arange(5)).tolist()
                if target == "grade" else None
            ),
        })
        results[target] = metrics

        per_image_path = report_dir / f"{target}_test_predictions.csv"
        with per_image_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=[
                    "id", "true_label", "predicted_label", "correct",
                    "probability_predicted_label",
                ],
            )
            writer.writeheader()
            for index, item in enumerate(test_items):
                predicted = int(predictions[index])
                class_position = int(np.flatnonzero(classes == predicted)[0])
                writer.writerow({
                    "id": item["id"],
                    "true_label": int(y_test[index]),
                    "predicted_label": predicted,
                    "correct": bool(predicted == y_test[index]),
                    "probability_predicted_label": float(
                        probabilities[index, class_position]
                    ),
                })

        joblib.dump(
            {
                "model": model,
                "target": target,
                "target_column": column.strip(),
                "feature_version": 1,
                "feature_size": int(train_features.shape[1]),
                "training_images": len(train_items),
                "cv_macro_f1_train_only": cv_macro_f1,
                "best_params": best_params,
                "classes": [int(value) for value in classes],
            },
            model_dir / f"idrid_{target}.joblib",
        )
        print(
            f"{target}: held-out macro-F1={metrics['macro_f1']:.4f}, "
            f"balanced accuracy={metrics['balanced_accuracy']:.4f}, "
            f"quadratic kappa={metrics['quadratic_weighted_kappa']:.4f}; "
            f"best CV macro-F1={cv_macro_f1:.4f}",
            flush=True,
        )
        print(f"Per-image predictions: {per_image_path}")

    _write_json(report_dir / "grading_summary.json", results)
    print(f"Saved trained grading models to {model_dir}")
    return results


def _train_lesions(root, output_dir, jobs):
    train_items = list_idrid_segmentation(root, "training")
    test_items = list_idrid_segmentation(root, "test")
    print(
        f"Training lesion models from {len(train_items)} images; "
        f"evaluating once on {len(test_items)} held-out images"
    )
    samples = collect_pixel_samples(train_items)
    for label in LESION_LABELS:
        if label in samples:
            print(
                f"{label}: {samples[label]['annotated_images']} annotated training images, "
                f"{len(samples[label]['targets'])} sampled pixels"
            )
    models = fit_lesion_models(samples, jobs=jobs)
    model_dir = output_dir / "models"
    report_dir = output_dir / "evaluation"
    save_lesion_models(models, model_dir)
    summary, per_image = evaluate_lesion_models(models, test_items)
    report_dir.mkdir(parents=True, exist_ok=True)
    metric_names = ("Dice", "IoU", "Sensitivity")
    with (report_dir / "lesion_test_per_image.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=("id", "label", *metric_names)
        )
        writer.writeheader()
        writer.writerows(per_image)
    _write_json(report_dir / "lesion_test_summary.json", summary)

    for label, metrics in summary.items():
        print(
            f"{label}: annotated test images={metrics['annotated_test_images']}, "
            f"Dice={metrics['Dice']:.4f}, IoU={metrics['IoU']:.4f}, "
            f"Sensitivity={metrics['Sensitivity']:.4f}",
            flush=True,
        )
    print(f"Saved trained lesion models to {model_dir}")
    return summary


def main():
    base = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Train IDRiD2 research baselines; preserve official test splits."
    )
    parser.add_argument(
        "--task", choices=("grading", "lesions", "all"), default="all"
    )
    parser.add_argument("--root", type=Path, default=base / "archive" / "Idrid2")
    parser.add_argument(
        "--output", type=Path, default=base / "output" / "idrid2"
    )
    parser.add_argument(
        "--jobs", type=int, default=1,
        help="Parallel SVM grid-search workers; default 1 limits memory use.",
    )
    args = parser.parse_args()
    if args.jobs == 0 or args.jobs < -1:
        parser.error("--jobs must be -1 or a positive integer")
    if not args.root.is_dir():
        parser.error(f"IDRiD2 directory not found: {args.root}")

    if args.task in ("grading", "all"):
        _train_grading(args.root, args.output, args.jobs)
    if args.task in ("lesions", "all"):
        _train_lesions(args.root, args.output, args.jobs)


if __name__ == "__main__":
    main()
