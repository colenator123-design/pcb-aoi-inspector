#!/usr/bin/env python3
"""Evaluate the C++ AOI localizer against Pascal VOC bounding boxes."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import tempfile
from typing import Iterable


Box = tuple[int, int, int, int]


def parse_boxes(value: str) -> list[Box]:
    if not value:
        return []
    return [tuple(map(int, item.split(":"))) for item in value.split(";")]  # type: ignore[misc]


def predicted_boxes(report: dict) -> list[Box]:
    return [
        (
            int(item["x"]),
            int(item["y"]),
            int(item["x"] + item["width"]),
            int(item["y"] + item["height"]),
        )
        for item in report["defects"]
    ]


def intersection_over_union(left: Box, right: Box) -> float:
    x1 = max(left[0], right[0])
    y1 = max(left[1], right[1])
    x2 = min(left[2], right[2])
    y2 = min(left[3], right[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    left_area = max(0, left[2] - left[0]) * max(0, left[3] - left[1])
    right_area = max(0, right[2] - right[0]) * max(0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union else 0.0


def match_boxes(predictions: Iterable[Box], targets: Iterable[Box], threshold: float) -> tuple[int, int, int]:
    predictions = list(predictions)
    targets = list(targets)
    candidates = sorted(
        (
            (intersection_over_union(prediction, target), prediction_index, target_index)
            for prediction_index, prediction in enumerate(predictions)
            for target_index, target in enumerate(targets)
        ),
        reverse=True,
    )
    used_predictions: set[int] = set()
    used_targets: set[int] = set()
    true_positives = 0
    for iou, prediction_index, target_index in candidates:
        if iou < threshold:
            break
        if prediction_index in used_predictions or target_index in used_targets:
            continue
        used_predictions.add(prediction_index)
        used_targets.add(target_index)
        true_positives += 1
    return true_positives, len(predictions) - true_positives, len(targets) - true_positives


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/PCB_DATASET"))
    parser.add_argument("--binary", type=Path, default=Path("build/pcb_aoi"))
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument(
        "--per-class",
        type=int,
        default=0,
        help="Evaluate this many samples from each class; overrides --limit",
    )
    parser.add_argument("--threshold", type=int, default=20)
    parser.add_argument("--min-area", type=float, default=10.0)
    parser.add_argument("--iou", type=float, default=0.25)
    parser.add_argument("--output", type=Path, default=Path("output/evaluation.json"))
    arguments = parser.parse_args()

    with arguments.manifest.open(newline="", encoding="utf-8") as manifest_file:
        rows = list(csv.DictReader(manifest_file))
    if arguments.per_class > 0:
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            grouped[row["defect_class"]].append(row)
        rows = [
            row
            for defect_class in sorted(grouped)
            for row in grouped[defect_class][: arguments.per_class]
        ]
    elif arguments.limit > 0:
        rows = rows[: arguments.limit]

    totals = {"true_positive": 0, "false_positive": 0, "false_negative": 0}
    class_stats: dict[str, dict[str, int]] = {}
    processing_times: list[float] = []
    failures: list[dict[str, str]] = []

    with tempfile.TemporaryDirectory(prefix="pcb-aoi-eval-") as temporary_directory:
        report_path = Path(temporary_directory) / "result.json"
        for index, row in enumerate(rows, start=1):
            command = [
                str(arguments.binary),
                "--reference", str(arguments.dataset_root / row["reference_path"]),
                "--inspected", str(arguments.dataset_root / row["image_path"]),
                "--json", str(report_path),
                "--threshold", str(arguments.threshold),
                "--min-area", str(arguments.min_area),
                "--no-align",
                "--no-image",
            ]
            completed = subprocess.run(command, capture_output=True, text=True, check=False)
            if completed.returncode not in (0, 2):
                failures.append({"sample_id": row["sample_id"], "error": completed.stderr.strip()})
                continue

            report = json.loads(report_path.read_text(encoding="utf-8"))
            tp, fp, fn = match_boxes(
                predicted_boxes(report),
                parse_boxes(row["boxes"]),
                arguments.iou,
            )
            stats = class_stats.setdefault(
                row["defect_class"],
                {"samples": 0, "true_positive": 0, "false_positive": 0, "false_negative": 0},
            )
            stats["samples"] += 1
            for name, value in (("true_positive", tp), ("false_positive", fp), ("false_negative", fn)):
                totals[name] += value
                stats[name] += value
            processing_times.append(float(report["processing_time_ms"]))
            print(f"[{index}/{len(rows)}] {row['sample_id']}: TP={tp} FP={fp} FN={fn}")

    tp = totals["true_positive"]
    fp = totals["false_positive"]
    fn = totals["false_negative"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    summary = {
        "samples_evaluated": len(rows) - len(failures),
        "iou_threshold": arguments.iou,
        **totals,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "mean_processing_time_ms": sum(processing_times) / len(processing_times) if processing_times else 0.0,
        "per_class": class_stats,
        "failures": failures,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

