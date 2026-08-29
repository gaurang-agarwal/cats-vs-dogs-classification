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

---

The sections below (M1-M5) describe what each part of the pipeline
implements in more detail, mapped to the assignment's milestones.

## M1 — Model Development & Experiment Tracking

Dataset: a stratified 4,000-image subset (2,000 cats / 2,000 dogs) of the
Kaggle "Dogs vs. Cats" dataset, sourced from Microsoft's public mirror.
See "Running Locally" steps 1-5 above for exact commands.

- Data versioning: DVC (`dvc.yaml`, `dvc.lock`, local remote in `.dvcstore/`).
- Model: `BaselineCNN` (4 conv blocks + FC head), saved as `models/model.pt`.
- Experiment tracking: MLflow, `sqlite:///mlflow.db` backend (see step 5).

Each run logs hyperparameters, per-epoch train/val loss & accuracy, final
test accuracy, and artifacts (`reports/loss_curves.png`,
`reports/confusion_matrix.png`, the model checkpoint).

## M2 — Model Packaging & Containerization

FastAPI service (`src/serving/app.py`) with `GET /health` and
`POST /predict` (multipart image upload -> `{label, probabilities}`).
See "Running Locally" steps 6 and 8 above for exact commands.

Dependencies are pinned in `requirements.txt` (full dev/training set) and
`requirements-serve.txt` (the minimal serving-only subset installed inside
the Docker image, from the CPU-only PyTorch wheel index to keep the image
small).

## M3 — CI Pipeline (`.github/workflows/ci.yml`)

On every push/PR to `main`: checks out the repo, installs
`requirements-dev.txt`, runs `pytest tests/`, then (on push to `main`) builds
the Docker image and pushes it to GHCR as
`ghcr.io/<owner>/<repo>:latest` and `:<sha>`.

Unit tests (`tests/test_preprocess.py`, `tests/test_inference.py`) cover the
image resize/split preprocessing functions and the model inference utility
functions.

## M4 — CD Pipeline & Deployment (`.github/workflows/cd.yml`)

Deployment target: Kubernetes (`deploy/k8s/deployment.yaml` +
`service.yaml`). The CD workflow runs on **GitHub Self-Hosted Runners** (`runs-on: self-hosted`) after a successful CI run on
`main`. It performs pre-execution cleanup, spins up an ephemeral `kind` cluster on the self-hosted runner, loads the image
that CI just pushed, applies the manifests, waits for rollout, then runs
`scripts/smoke_test.sh` against the deployed service (health check + one
prediction call). Upon completion, it tears down the deployment and `kind` cluster to free resources.

### Running a Self-Hosted Runner
1. Download and extract the GitHub Actions runner package into `actions-runner/`.
2. Register the runner using your GitHub repository token:
   ```bash
   ./config.sh --url https://github.com/gaurang-agarwal/cats-vs-dogs-classification --token <YOUR_RUNNER_TOKEN>
   ```
3. Start the runner process:
   ```bash
   ./run.sh
   ```

To run the same deployment locally against `kind`, see "Running Locally"
step 9 above.

## M5 — Monitoring, Logs & Final Submission

- **Logging**: `src/serving/logging_middleware.py` logs structured JSON
  request/response records (method, path, status code, latency, client IP)
  to `logs/app.log` — never the raw image payload.
- **Metrics**: `src/serving/metrics.py` exposes Prometheus counters/
  histograms (request count, request latency) at `GET /metrics`.
- **Post-deployment performance tracking**: `scripts/simulate_traffic.py`
  sends a batch of requests sampled from the held-out test split (known true
  labels) to a running instance of the service, computes
  accuracy/precision/recall/F1, and writes `reports/post_deploy_eval.json`
  (optionally logging the same metrics to MLflow with `--log-mlflow`).
  See "Running Locally" step 10 above.

### Packaging the submission

```bash
./scripts/package_submission.sh submission.zip
```

Bundles source code, DVC/CI/CD/Docker/k8s configs, `models/model.pt`, and
reports into `submission.zip`.

### Screen recording checklist (< 5 min)

1. Make a small code change (e.g. tweak a log message) and `git push`.
2. Show the CI run: tests passing, Docker image built and pushed to GHCR.
3. Show the CD run: kind cluster spin-up, deployment rollout, smoke test
   passing.
4. `curl` the live `/health` and `/predict` endpoints with a real image.
5. Show `GET /metrics` and `logs/app.log` to demonstrate monitoring.
6. Show an MLflow run (`mlflow ui`) with logged params/metrics/artifacts.
