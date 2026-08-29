"""Unit tests for the data preprocessing functions."""
from pathlib import Path

from PIL import Image

from src.data.preprocess import resize_and_save, split_files


def test_resize_and_save_produces_correct_size_and_mode(tmp_path: Path):
    src_path = tmp_path / "source.jpg"
    Image.new("RGB", (500, 300), color=(10, 20, 30)).save(src_path)

    dst_path = tmp_path / "out" / "resized.jpg"
    resize_and_save(src_path, dst_path, image_size=224)

    assert dst_path.exists()
    with Image.open(dst_path) as img:
        assert img.size == (224, 224)
        assert img.mode == "RGB"


def test_resize_and_save_converts_grayscale_to_rgb(tmp_path: Path):
    src_path = tmp_path / "gray.jpg"
    Image.new("L", (100, 100), color=128).save(src_path)

    dst_path = tmp_path / "gray_out.jpg"
    resize_and_save(src_path, dst_path, image_size=64)

    with Image.open(dst_path) as img:
        assert img.mode == "RGB"
        assert img.size == (64, 64)


def test_split_files_respects_ratios_and_is_deterministic():
    files = [Path(f"img_{i}.jpg") for i in range(100)]

    splits_a = split_files(files, train_split=0.8, val_split=0.1, seed=42)
    splits_b = split_files(files, train_split=0.8, val_split=0.1, seed=42)

    assert len(splits_a["train"]) == 80
    assert len(splits_a["val"]) == 10
    assert len(splits_a["test"]) == 10
    assert splits_a["train"] == splits_b["train"]
    assert splits_a["val"] == splits_b["val"]
    assert splits_a["test"] == splits_b["test"]


def test_split_files_produces_disjoint_sets():
    files = [Path(f"img_{i}.jpg") for i in range(50)]
    splits = split_files(files, train_split=0.8, val_split=0.1, seed=0)

    train_set = set(splits["train"])
    val_set = set(splits["val"])
    test_set = set(splits["test"])

    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)
    assert train_set | val_set | test_set == set(files)
