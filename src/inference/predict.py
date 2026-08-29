"""Model loading and prediction utility functions shared by the API and tests."""
import io
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.models.cnn import BaselineCNN

IDX_TO_CLASS = {0: "cat", 1: "dog"}

_NORMALIZE_MEAN = [0.485, 0.456, 0.406]
_NORMALIZE_STD = [0.229, 0.224, 0.225]


def load_model(model_path: str, device: torch.device | None = None) -> tuple[BaselineCNN, dict]:
    device = device or torch.device("cpu")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    image_size = checkpoint["image_size"]

    model = BaselineCNN(num_classes=2, input_size=image_size)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    metadata = {
        "image_size": image_size,
        "class_to_idx": checkpoint["class_to_idx"],
    }
    return model, metadata


def build_inference_transform(image_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=_NORMALIZE_MEAN, std=_NORMALIZE_STD),
    ])


def preprocess_image_bytes(image_bytes: bytes, image_size: int) -> torch.Tensor:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    transform = build_inference_transform(image_size)
    return transform(image).unsqueeze(0)


def predict_tensor(model: BaselineCNN, tensor: torch.Tensor, device: torch.device | None = None) -> dict:
    device = device or torch.device("cpu")
    tensor = tensor.to(device)
    with torch.no_grad():
        logits = model(tensor)
        probabilities = torch.softmax(logits, dim=1).squeeze(0)

    predicted_idx = int(torch.argmax(probabilities).item())
    return {
        "label": IDX_TO_CLASS[predicted_idx],
        "probabilities": {
            IDX_TO_CLASS[0]: round(float(probabilities[0]), 6),
            IDX_TO_CLASS[1]: round(float(probabilities[1]), 6),
        },
    }


def predict_image_bytes(model: BaselineCNN, image_bytes: bytes, image_size: int, device: torch.device | None = None) -> dict:
    tensor = preprocess_image_bytes(image_bytes, image_size)
    return predict_tensor(model, tensor, device)
