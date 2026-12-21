"""Evaluate the fixed DRIVE vessel pipeline on HRF as an external dataset."""

import argparse
import csv
from pathlib import Path

import numpy as np

from data_prep import list_hrf, load_hrf_item
from pipeline import metrics, segment


METRIC_KEYS = ("Acc", "Sens", "Spec", "Dice", "IoU", "AUC")


def _mean(values):
    valid = [value for value in values if np.isfinite(value)]
    return float(np.mean(valid)) if valid else float("nan")


def evaluate(root, output):
    """Run the unchanged vessel settings on each HRF image and save CSV reports."""
    items = list_hrf(root)
    rows = []
    for index, metadata in enumerate(items, start=1):
        item = load_hrf_item(metadata)
        prediction, score = segment(item["rgb"], item["fov"])
        row = {
            "id": item["id"],
            "filename_group": item["group"],
            **metrics(prediction, item["gt"], score, item["fov"]),
        }
        rows.append(row)
        print(f"Evaluated {index}/{len(items)}: {item['id']}", flush=True)

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=("id", "filename_group", *METRIC_KEYS)
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"HRF external evaluation: {len(rows)} images")
    for key in METRIC_KEYS:
        print(f"  {key}: {_mean([row[key] for row in rows]):.4f}")
    print(f"Per-image results: {output}")
    print(
        "Use these results as external evaluation only; do not tune thresholds "
        "or morphology parameters on HRF."
    )
    return rows


def main():
    base = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Evaluate the fixed vessel pipeline on HRF."
    )
    parser.add_argument("--root", default=str(base / "archive" / "HRF"))
    parser.add_argument(
        "--output",
        default=str(base / "output" / "hrf_external_metrics.csv"),
    )
    args = parser.parse_args()
    evaluate(args.root, args.output)


if __name__ == "__main__":
    main()
