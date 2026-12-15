#!/usr/bin/env python3
"""Build a reproducible manifest from the Kaggle PCB Defects dataset."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET


def parse_annotation(path: Path) -> tuple[str, list[tuple[int, int, int, int]]]:
    root = ET.parse(path).getroot()
    boxes: list[tuple[int, int, int, int]] = []
    labels: list[str] = []
    for item in root.findall("object"):
        label = (item.findtext("name") or "unknown").strip()
        box = item.find("bndbox")
        if box is None:
            continue
        labels.append(label)
        boxes.append(
            (
                int(box.findtext("xmin", "0")),
                int(box.findtext("ymin", "0")),
                int(box.findtext("xmax", "0")),
                int(box.findtext("ymax", "0")),
            )
        )
    return (labels[0] if labels else "unknown"), boxes


def build_manifest(dataset_root: Path, output_path: Path) -> dict:
    annotations_root = dataset_root / "Annotations"
    images_root = dataset_root / "images"
    references_root = dataset_root / "PCB_USED"
    if not annotations_root.is_dir():
        raise FileNotFoundError(f"Missing annotations directory: {annotations_root}")

    rows: list[dict[str, str | int]] = []
    class_counts: Counter[str] = Counter()
    object_counts: Counter[str] = Counter()
    missing_files: list[str] = []

    for annotation_path in sorted(annotations_root.glob("*/*.xml")):
        image_path = images_root / annotation_path.parent.name / f"{annotation_path.stem}.jpg"
        board_id = annotation_path.stem.split("_", 1)[0]
        reference_path = references_root / f"{board_id}.JPG"
        if not image_path.exists() or not reference_path.exists():
            missing_files.append(annotation_path.as_posix())
            continue

        defect_class, boxes = parse_annotation(annotation_path)
        class_counts[defect_class] += 1
        object_counts[defect_class] += len(boxes)
        rows.append(
            {
                "sample_id": annotation_path.stem,
                "board_id": board_id,
                "defect_class": defect_class,
                "object_count": len(boxes),
                "reference_path": reference_path.relative_to(dataset_root).as_posix(),
                "image_path": image_path.relative_to(dataset_root).as_posix(),
                "annotation_path": annotation_path.relative_to(dataset_root).as_posix(),
                "boxes": ";".join(
                    f"{xmin}:{ymin}:{xmax}:{ymax}"
                    for xmin, ymin, xmax, ymax in boxes
                ),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "samples": len(rows),
        "boards": len({row["board_id"] for row in rows}),
        "class_image_counts": dict(sorted(class_counts.items())),
        "class_object_counts": dict(sorted(object_counts.items())),
        "missing_files": missing_files,
    }
    output_path.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/PCB_DATASET"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/manifest.csv"),
    )
    arguments = parser.parse_args()
    summary = build_manifest(arguments.dataset_root, arguments.output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

