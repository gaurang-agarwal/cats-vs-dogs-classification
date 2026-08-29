"""Train the baseline CNN on the cats vs dogs dataset, tracking runs with MLflow."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader

from src.data.dataset import CatsDogsDataset, IDX_TO_CLASS
from src.models.cnn import BaselineCNN


def load_params(params_path: str) -> dict:
    with open(params_path) as f:
        return yaml.safe_load(f)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def evaluate_test_set(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
    return all_labels, all_preds


def plot_loss_curves(history: dict, output_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_confusion_matrix(labels, preds, output_path: Path) -> None:
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(cm, display_labels=[IDX_TO_CLASS[0], IDX_TO_CLASS[1]])
    fig, ax = plt.subplots(figsize=(4, 4))
    disp.plot(ax=ax, colorbar=False)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", default="params.yaml")
    parser.add_argument("--data-dir", default="data/processed")
    parser.add_argument("--model-out", default="models/model.pt")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()

    params = load_params(args.params)
    data_params = params["data"]
    train_params = params["train"]
    image_size = data_params["image_size"]

    torch.manual_seed(data_params["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    print(f"Using device: {device}")

    data_dir = Path(args.data_dir)
    train_ds = CatsDogsDataset(data_dir / "train", image_size, train=True)
    val_ds = CatsDogsDataset(data_dir / "val", image_size, train=False)
    test_ds = CatsDogsDataset(data_dir / "test", image_size, train=False)
    print(f"Loaded dataset from {data_dir}: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_loader = DataLoader(train_ds, batch_size=train_params["batch_size"], shuffle=True, num_workers=train_params["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=train_params["batch_size"], shuffle=False, num_workers=train_params["num_workers"])
    test_loader = DataLoader(test_ds, batch_size=train_params["batch_size"], shuffle=False, num_workers=train_params["num_workers"])

    model = BaselineCNN(num_classes=2, input_size=image_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=train_params["learning_rate"])

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("cats-vs-dogs-baseline")

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run() as run:
        print(f"Started MLflow run {run.info.run_id} (experiment: cats-vs-dogs-baseline)")
        print(f"Training BaselineCNN for {train_params['epochs']} epochs "
              f"(batch_size={train_params['batch_size']}, lr={train_params['learning_rate']})")
        mlflow.log_params({
            "model": "BaselineCNN",
            "image_size": image_size,
            "batch_size": train_params["batch_size"],
            "epochs": train_params["epochs"],
            "learning_rate": train_params["learning_rate"],
            "train_size": len(train_ds),
            "val_size": len(val_ds),
            "test_size": len(test_ds),
            "augmentation": True,
            "device": str(device),
        })

        for epoch in range(1, train_params["epochs"] + 1):
            train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
            val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }, step=epoch)

            print(f"epoch {epoch}/{train_params['epochs']} "
                  f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                  f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        test_labels, test_preds = evaluate_test_set(model, test_loader, device)
        test_acc = sum(1 for a, b in zip(test_labels, test_preds) if a == b) / len(test_labels)
        mlflow.log_metric("test_acc", test_acc)
        print(f"test_acc={test_acc:.4f}")

        loss_curve_path = reports_dir / "loss_curves.png"
        cm_path = reports_dir / "confusion_matrix.png"
        plot_loss_curves(history, loss_curve_path)
        plot_confusion_matrix(test_labels, test_preds, cm_path)
        mlflow.log_artifact(str(loss_curve_path))
        mlflow.log_artifact(str(cm_path))

        model_out = Path(args.model_out)
        model_out.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "state_dict": model.state_dict(),
            "class_to_idx": {"cat": 0, "dog": 1},
            "image_size": image_size,
        }, model_out)
        mlflow.log_artifact(str(model_out))

        print(f"Saved model to {model_out}")
        print(f"Training complete. Run '{run.info.run_id}' finished with test_acc={test_acc:.4f}. "
              f"View with: mlflow ui --backend-store-uri sqlite:///mlflow.db")


if __name__ == "__main__":
    main()
