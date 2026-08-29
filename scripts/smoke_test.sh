#!/usr/bin/env bash
# Post-deploy smoke test: checks the health endpoint and one prediction call.
# Fails (non-zero exit) if either check fails.
set -euo pipefail

BASE_URL="${1:-${BASE_URL:-http://localhost:8000}}"
IMAGE_PATH="${2:-${IMAGE_PATH:-}}"

if [ -z "$IMAGE_PATH" ]; then
  if [ -f "tests/fixtures/sample_cat.jpg" ]; then
    IMAGE_PATH="tests/fixtures/sample_cat.jpg"
  else
    IMAGE_PATH=$(find data/processed/test -name "*.jpg" | head -n 1 || true)
  fi
fi

echo "Smoke testing service at ${BASE_URL}"

echo "-> Checking /health"
HEALTH_RESPONSE=$(curl -sf --max-time 10 "${BASE_URL}/health")
echo "   response: ${HEALTH_RESPONSE}"

if ! echo "$HEALTH_RESPONSE" | grep -q '"status":"ok"'; then
  echo "FAIL: health endpoint did not report status ok"
  exit 1
fi

if [ -z "$IMAGE_PATH" ] || [ ! -f "$IMAGE_PATH" ]; then
  echo "FAIL: no sample image found for prediction smoke test (looked at: ${IMAGE_PATH})"
  exit 1
fi

echo "-> Checking /predict with ${IMAGE_PATH}"
PREDICT_RESPONSE=$(curl -sf --max-time 15 -X POST "${BASE_URL}/predict" -F "file=@${IMAGE_PATH};type=image/jpeg")
echo "   response: ${PREDICT_RESPONSE}"

if ! echo "$PREDICT_RESPONSE" | grep -q '"label"'; then
  echo "FAIL: predict endpoint did not return a label"
  exit 1
fi

echo "Smoke tests passed."
