"""Download the Kaggle Cats vs Dogs dataset and build a stratified subset.

Source: Microsoft's original mirror of the dataset used by the Kaggle
"Dogs vs. Cats" competition. Requires no authentication.
"""
import argparse
import random
import shutil
import zipfile
from pathlib import Path

import requests
import yaml
from PIL import Image

CLASSES = ["Cat", "Dog"]


def load_params(params_path: str) -> dict:
    with open(params_path) as f:
        return yaml.safe_load(f)


def download_zip(url: str, dest_path: Path) -> None:
    if dest_path.exists():
        print(f"Zip already downloaded at {dest_path}, skipping download.")
        return
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading dataset from {url} ...")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        downloaded = 0
        with open(dest_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                downloaded += len(chunk)
                if total:
                    pct = 100 * downloaded / total
                    print(f"\r  {downloaded / 1e6:.1f}MB / {total / 1e6:.1f}MB ({pct:.1f}%)", end="")
    print("\nDownload complete.")


def extract_zip(zip_path: Path, extract_dir: Path) -> None:
    marker = extract_dir / "PetImages"
    if marker.exists():
        print(f"Already extracted at {marker}, skipping extraction.")
        return
    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)
    print("Extraction complete.")


def is_valid_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.convert("RGB")
        return True
    except Exception:
        return False


def build_subset(pet_images_dir: Path, output_dir: Path, images_per_class: int, seed: int) -> None:
    rng = random.Random(seed)
    for cls in CLASSES:
        src_dir = pet_images_dir / cls
        dst_dir = output_dir / cls.lower()
        dst_dir.mkdir(parents=True, exist_ok=True)

        candidates = sorted(src_dir.glob("*.jpg"))
        rng.shuffle(candidates)

        kept = 0
        for img_path in candidates:
            if kept >= images_per_class:
                break
            if not is_valid_image(img_path):
                continue
            shutil.copy2(img_path, dst_dir / img_path.name)
            kept += 1
        print(f"{cls}: kept {kept}/{images_per_class} valid images")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--work-dir", default="data/_download_cache")
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()

    params = load_params(args.params)["data"]
    work_dir = Path(args.work_dir)
    output_dir = Path(args.output_dir)

    zip_path = work_dir / "kagglecatsanddogs.zip"
    print(f"Building stratified subset: {params['images_per_class']} images/class -> {output_dir}")
    download_zip(params["dataset_url"], zip_path)
    extract_zip(zip_path, work_dir)

    build_subset(
        pet_images_dir=work_dir / "PetImages",
        output_dir=output_dir,
        images_per_class=params["images_per_class"],
        seed=params["seed"],
    )
    print(f"Data download stage complete. Raw subset available at {output_dir}")


if __name__ == "__main__":
    main()
