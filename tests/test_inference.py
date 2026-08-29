"""Unit tests for the model inference utility functions."""
import io

import torch
from PIL import Image

from src.inference.predict import (
    IDX_TO_CLASS,
    load_model,
    predict_image_bytes,
    predict_tensor,
    preprocess_image_bytes,
)
from src.models.cnn import BaselineCNN


def test_predict_tensor_returns_valid_label_and_probabilities():
    model = BaselineCNN(num_classes=2, input_size=64)
    model.eval()
    tensor = torch.randn(1, 3, 64, 64)

    result = predict_tensor(model, tensor)

    assert result["label"] in IDX_TO_CLASS.values()
    assert set(result["probabilities"].keys()) == {"cat", "dog"}
    total_prob = sum(result["probabilities"].values())
    assert abs(total_prob - 1.0) < 1e-3


def test_preprocess_image_bytes_produces_correct_tensor_shape():
    image = Image.new("RGB", (300, 200), color=(200, 50, 10))
    buf = io.BytesIO()
    image.save(buf, format="JPEG")

    tensor = preprocess_image_bytes(buf.getvalue(), image_size=224)

    assert tensor.shape == (1, 3, 224, 224)


def test_predict_image_bytes_end_to_end_with_untrained_model():
    model = BaselineCNN(num_classes=2, input_size=224)
    model.eval()

    image = Image.new("RGB", (224, 224), color=(100, 150, 200))
    buf = io.BytesIO()
    image.save(buf, format="JPEG")

    result = predict_image_bytes(model, buf.getvalue(), image_size=224)

    assert result["label"] in ("cat", "dog")
    assert 0.0 <= result["probabilities"]["cat"] <= 1.0
    assert 0.0 <= result["probabilities"]["dog"] <= 1.0


def test_load_model_from_checkpoint():
    model, metadata = load_model("models/model.pt")

    assert metadata["image_size"] == 224
    assert metadata["class_to_idx"] == {"cat": 0, "dog": 1}

    image = Image.new("RGB", (224, 224), color=(50, 80, 120))
    buf = io.BytesIO()
    image.save(buf, format="JPEG")
    result = predict_image_bytes(model, buf.getvalue(), metadata["image_size"])
    assert result["label"] in ("cat", "dog")
