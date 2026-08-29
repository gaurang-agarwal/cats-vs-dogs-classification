"""FastAPI inference service for the cats vs dogs classifier."""
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import Response

from src.inference.predict import load_model, predict_image_bytes
from src.serving.logging_middleware import RequestLoggingMiddleware, configure_logging
from src.serving.metrics import render_metrics
from src.serving.schemas import HealthResponse, PredictionResponse

MODEL_PATH = os.environ.get("MODEL_PATH", "models/model.pt")

model_state: dict = {"model": None, "metadata": None}
logger = logging.getLogger("inference_service")


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    logger.info("Starting Cats vs Dogs inference service, loading model from %s", MODEL_PATH)
    try:
        model, metadata = load_model(MODEL_PATH)
        model_state["model"] = model
        model_state["metadata"] = metadata
        logger.info(
            "Model loaded successfully (image_size=%s, classes=%s). Service is ready to accept requests.",
            metadata["image_size"], metadata["class_to_idx"],
        )
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
    yield
    logger.info("Shutting down Cats vs Dogs inference service")


app = FastAPI(title="Cats vs Dogs Inference Service", lifespan=lifespan)
app.add_middleware(RequestLoggingMiddleware)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok", model_loaded=model_state["model"] is not None)


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    if model_state["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    if file.content_type not in ("image/jpeg", "image/png", "image/jpg"):
        raise HTTPException(status_code=400, detail="Unsupported file type, expected an image")

    image_bytes = await file.read()
    try:
        result = predict_image_bytes(
            model_state["model"],
            image_bytes,
            model_state["metadata"]["image_size"],
        )
    except Exception:
        raise HTTPException(status_code=400, detail="Could not process the uploaded image")

    logger.info(
        "Prediction served: filename=%s label=%s probabilities=%s",
        file.filename, result["label"], result["probabilities"],
    )
    return PredictionResponse(**result)


@app.get("/metrics")
def metrics() -> Response:
    body, content_type = render_metrics()
    return Response(content=body, media_type=content_type)
