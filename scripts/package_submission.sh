#!/usr/bin/env bash
# Package source code, configs (DVC/CI/CD/Docker/k8s), and trained model
# artifacts into a single submission zip.
set -euo pipefail

OUTPUT="${1:-submission.zip}"

rm -f "$OUTPUT"

zip -r "$OUTPUT" \
  src \
  tests \
  scripts \
  docker \
  deploy \
  .github \
  models \
  reports \
  dvc.yaml \
  dvc.lock \
  params.yaml \
  .dvc/config \
  .dvcignore \
  requirements.txt \
  requirements-dev.txt \
  requirements-serve.txt \
  mlflow.db \
  README.md \
  .gitignore \
  .dockerignore \
  -x "*/__pycache__/*" "*.pyc" \
  -x "*/.DS_Store"

echo "Created ${OUTPUT}"
unzip -l "$OUTPUT" | tail -5
