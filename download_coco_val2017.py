from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path


COCO_URLS = {
    "val2017": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}


def download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {destination}")
    with urllib.request.urlopen(url) as response, destination.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    return destination


def extract(zip_path: Path, target_dir: Path) -> None:
    print(f"Extracting {zip_path} -> {target_dir}")
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(target_dir)


def parse_args():
    parser = argparse.ArgumentParser(description="Download COCO val2017 images and captions.")
    parser.add_argument("--output-dir", type=str, default="./data/coco", help="Destination directory.")
    parser.add_argument("--keep-zips", action="store_true", help="Do not remove zip archives after extraction.")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    val_zip = download(COCO_URLS["val2017"], output_dir / "val2017.zip")
    annotations_zip = download(COCO_URLS["annotations"], output_dir / "annotations_trainval2017.zip")

    extract(val_zip, output_dir)
    extract(annotations_zip, output_dir)

    if not args.keep_zips:
        val_zip.unlink(missing_ok=True)
        annotations_zip.unlink(missing_ok=True)
    print("COCO val2017 download completed.")


if __name__ == "__main__":
    main()

