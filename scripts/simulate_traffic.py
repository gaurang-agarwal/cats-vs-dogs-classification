"""Send a batch of requests with known true labels to a running inference
service and report post-deployment model performance metrics."""
import argparse
import json
import random
import time
from pathlib import Path

import mlflow
import requests
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

CLASSES = ["cat", "dog"]


def sample_test_images(test_dir: Path, num_per_class: int, seed: int) -> list[tuple[Path, str]]:
    rng = random.Random(seed)
    samples = []
    for cls in CLASSES:
        files = sorted((test_dir / cls).glob("*.jpg"))
        rng.shuffle(files)
        for f in files[:num_per_class]:
            samples.append((f, cls))
    rng.shuffle(samples)
    return samples


def send_prediction_request(base_url: str, image_path: Path) -> dict:
    with open(image_path, "rb") as f:
        response = requests.post(
            f"{base_url}/predict",
            files={"file": (image_path.name, f, "image/jpeg")},
            timeout=15,
        )
    response.raise_for_status()
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--test-dir", default="data/processed/test")
    parser.add_argument("--num-per-class", type=int, default=25)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", default="reports/post_deploy_eval.json")
    parser.add_argument("--log-mlflow", action="store_true")
    args = parser.parse_args()

    samples = sample_test_images(Path(args.test_dir), args.num_per_class, args.seed)
    print(f"Sending {len(samples)} simulated requests to {args.base_url} ...")

    true_labels, pred_labels, latencies = [], [], []
    for image_path, true_label in samples:
        start = time.perf_counter()
        result = send_prediction_request(args.base_url, image_path)
        latencies.append(time.perf_counter() - start)
        true_labels.append(true_label)
        pred_labels.append(result["label"])

    accuracy = accuracy_score(true_labels, pred_labels)
    precision = precision_score(true_labels, pred_labels, pos_label="dog", zero_division=0)
    recall = recall_score(true_labels, pred_labels, pos_label="dog", zero_division=0)
    f1 = f1_score(true_labels, pred_labels, pos_label="dog", zero_division=0)
    avg_latency_ms = (sum(latencies) / len(latencies)) * 1000

    report = {
        "timestamp": time.time(),
        "base_url": args.base_url,
        "num_requests": len(samples),
        "accuracy": accuracy,
        "precision_dog": precision,
        "recall_dog": recall,
        "f1_dog": f1,
        "avg_latency_ms": avg_latency_ms,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Report saved to {output_path}")

    if args.log_mlflow:
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("cats-vs-dogs-baseline")
        with mlflow.start_run(run_name="post-deployment-eval"):
            mlflow.set_tag("stage", "post-deployment")
            mlflow.log_metrics({
                "post_deploy_accuracy": accuracy,
                "post_deploy_precision_dog": precision,
                "post_deploy_recall_dog": recall,
                "post_deploy_f1_dog": f1,
                "post_deploy_avg_latency_ms": avg_latency_ms,
            })
            mlflow.log_artifact(str(output_path))


if __name__ == "__main__":
    main()
