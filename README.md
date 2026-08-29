# Cats vs Dogs — End-to-End MLOps Pipeline

Binary image classification (cats vs dogs) for a pet adoption platform, with a
full MLOps pipeline covering data/model versioning, experiment tracking,
packaging, containerization, CI, CD, and monitoring.

## Project layout

```
src/
  data/        download.py, preprocess.py, dataset.py
  models/      cnn.py (BaselineCNN), train.py
  inference/   predict.py (shared pre/post-processing + model loading)
  serving/     app.py (FastAPI), schemas.py, logging_middleware.py, metrics.py
tests/         pytest unit tests + fixtures/ sample images for smoke tests
docker/        Dockerfile
deploy/k8s/    deployment.yaml, service.yaml
.github/workflows/  ci.yml, cd.yml
scripts/       smoke_test.sh, simulate_traffic.py, package_submission.sh
dvc.yaml, params.yaml, .dvc/   DVC pipeline (download_data -> preprocess)
models/model.pt                trained baseline CNN checkpoint
mlflow.db, reports/            MLflow tracking DB, confusion matrix, loss curves
```

## Running Locally (Step-by-Step)

This section walks through everything from a fresh clone to a running
prediction API on your machine. Skip steps you don't need (e.g. skip
training if you already have `models/model.pt`).

### Prerequisites

- Python 3.12 (PyTorch wheels used here don't yet support newer versions)
- `git`
- Optional: Docker (for M2 containerization), `kind` + `kubectl` (for M4)

### 1. Clone and create a virtual environment

```bash
git clone <repo-url> ml-ops-assignment-2
cd ml-ops-assignment-2
python3.12 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements-dev.txt
```

On Linux without a CUDA GPU, install the CPU-only PyTorch wheels instead
(much smaller/faster):

```bash
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-dev.txt
```

### 3. Get the data

The repo ships with DVC pipeline definitions (`dvc.yaml`, `params.yaml`) that
download a stratified 4,000-image subset of the Kaggle "Dogs vs. Cats"
dataset and preprocess it (resize to 224x224, split 80/10/10 train/val/test).

```bash
dvc repro
```

This populates `data/raw/` (downloaded subset) and `data/processed/`
(resized + split images). It's safe to re-run — DVC skips stages whose
inputs haven't changed.

### 4. Train the model

```bash
python -m src.models.train --params params.yaml \
  --data-dir data/processed --model-out models/model.pt --reports-dir reports
```

Watch the console for proof-of-execution logs: device used, dataset sizes,
the MLflow run ID, per-epoch train/val loss & accuracy, and a final summary
line with test accuracy. This produces `models/model.pt`,
`reports/loss_curves.png`, and `reports/confusion_matrix.png`.

### 5. Inspect experiment tracking (MLflow)

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://localhost:5000 to see logged params, metrics, and artifacts for
every run.

### 6. Run the API locally

```bash
MODEL_PATH=models/model.pt uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
```

In another terminal:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -F "file=@tests/fixtures/sample_cat.jpg;type=image/jpeg"
curl http://localhost:8000/metrics
```

Check `logs/app.log` for structured JSON request logs plus model
load/prediction log lines.

### 7. Run the test suite

```bash
pytest tests/ -v
```

### 8. (Optional) Build and run in Docker

```bash
docker build -f docker/Dockerfile -t cats-dogs-classifier:latest .
docker run --rm -p 8000:8000 cats-dogs-classifier:latest
curl http://localhost:8000/health
```

### 9. (Optional) Deploy to a local `kind` cluster

Requires `kind` and `kubectl` already installed.

```bash
kind create cluster --name cats-dogs
docker build -f docker/Dockerfile -t cats-dogs-classifier:latest .
kind load docker-image cats-dogs-classifier:latest --name cats-dogs
sed "s#IMAGE_PLACEHOLDER#cats-dogs-classifier:latest#" deploy/k8s/deployment.yaml | kubectl apply -f -
kubectl apply -f deploy/k8s/service.yaml
kubectl rollout status deployment/cats-dogs-classifier
kubectl port-forward svc/cats-dogs-classifier 8000:80 &
./scripts/smoke_test.sh http://localhost:8000
```

### 10. (Optional) Simulate post-deployment traffic

With the API running (locally, in Docker, or in `kind`):

```bash
python scripts/simulate_traffic.py --base-url http://localhost:8000 --num-per-class 25 --log-mlflow
```

Writes `reports/post_deploy_eval.json` with accuracy/precision/recall/F1
computed against known labels from the held-out test split.

