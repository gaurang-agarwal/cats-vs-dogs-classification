"""Resize raw images to a standard size and split into train/val/test sets."""
import argparse
import random
from pathlib import Path

import yaml
from PIL import Image

CLASSES = ["cat", "dog"]


def load_params(params_path: str) -> dict:
    with open(params_path) as f:
        return yaml.safe_load(f)


def split_files(files: list, train_split: float, val_split: float, seed: int) -> dict:
    rng = random.Random(seed)
    shuffled = files[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(n * train_split)
    n_val = int(n * val_split)

    return {
        "train": shuffled[:n_train],
        "val": shuffled[n_train:n_train + n_val],
        "test": shuffled[n_train + n_val:],
    }


def resize_and_save(src_path: Path, dst_path: Path, image_size: int) -> None:
    with Image.open(src_path) as img:
        img = img.convert("RGB")
        img = img.resize((image_size, image_size), Image.BILINEAR)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(dst_path, format="JPEG", quality=95)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--input-dir", default="data/raw")
    parser.add_argument("--output-dir", default="data/processed")
    args = parser.parse_args()

    params = load_params(args.params)["data"]
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    print(f"Preprocessing images from {input_dir} -> {output_dir} "
          f"(image_size={params['image_size']}, split={params['train_split']}/{params['val_split']}/{params['test_split']})")

    total_counts = {"train": 0, "val": 0, "test": 0}
    for cls in CLASSES:
        files = sorted((input_dir / cls).glob("*.jpg"))
        splits = split_files(files, params["train_split"], params["val_split"], params["seed"])

        for split_name, split_files_list in splits.items():
            for src_path in split_files_list:
                dst_path = output_dir / split_name / cls / src_path.name
                resize_and_save(src_path, dst_path, params["image_size"])
            total_counts[split_name] += len(split_files_list)
            print(f"{cls}/{split_name}: {len(split_files_list)} images")

    total = sum(total_counts.values())
    print(f"Preprocessing complete. Total images: {total} "
          f"(train={total_counts['train']}, val={total_counts['val']}, test={total_counts['test']})")


if __name__ == "__main__":
    main()
