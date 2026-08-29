"""PyTorch Dataset and transforms for the cats vs dogs classifier."""
from pathlib import Path

from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

CLASS_TO_IDX = {"cat": 0, "dog": 1}
IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}


def build_transforms(image_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


class CatsDogsDataset(Dataset):
    def __init__(self, root_dir: str, image_size: int, train: bool):
        self.samples = []
        root = Path(root_dir)
        for cls_name, cls_idx in CLASS_TO_IDX.items():
            for img_path in sorted((root / cls_name).glob("*.jpg")):
                self.samples.append((img_path, cls_idx))
        self.transform = build_transforms(image_size, train)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, label = self.samples[idx]
        with Image.open(img_path) as img:
            img = img.convert("RGB")
            img = self.transform(img)
        return img, label
