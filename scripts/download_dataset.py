#!/usr/bin/env python3
"""Download the public Kaggle PCB Defects archive and extract the original set."""

from __future__ import annotations

import argparse
from pathlib import Path
from urllib.request import Request, urlopen
from zipfile import ZipFile


DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/akhatova/pcb-defects"
PREFIXES = (
    "PCB_DATASET/Annotations/",
    "PCB_DATASET/images/",
    "PCB_DATASET/PCB_USED/",
)


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_suffix(destination.suffix + ".part")
    request = Request(url, headers={"User-Agent": "pcb-aoi-inspector/0.1"})
    with urlopen(request) as response, temporary_path.open("wb") as output:
        total = int(response.headers.get("Content-Length", "0"))
        copied = 0
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            copied += len(chunk)
            if total:
                print(f"\rDownloading: {copied / total:6.1%}", end="", flush=True)
    print()
    temporary_path.replace(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--keep-zip", action="store_true")
    arguments = parser.parse_args()
    archive_path = arguments.data_dir / "pcb-defects.zip"

    if not archive_path.exists():
        download(DATASET_URL, archive_path)
    else:
        print(f"Using existing archive: {archive_path}")

    with ZipFile(archive_path) as archive:
        members = [
            member
            for member in archive.namelist()
            if member.startswith(PREFIXES)
        ]
        print(f"Extracting {len(members)} original dataset files...")
        archive.extractall(arguments.data_dir, members=members)

    if not arguments.keep_zip:
        archive_path.unlink(missing_ok=True)
    print(f"Dataset ready: {arguments.data_dir / 'PCB_DATASET'}")


if __name__ == "__main__":
    main()
