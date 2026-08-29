"""Structured request/response logging middleware, excluding sensitive payload data."""
import json
import logging
import time
from pathlib import Path

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request

from src.serving.metrics import REQUEST_COUNT, REQUEST_LATENCY

logger = logging.getLogger("inference_service")
logger.setLevel(logging.INFO)


def configure_logging(log_path: str = "logs/app.log") -> None:
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    if logger.handlers:
        return
    handler = logging.FileHandler(log_path)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(stream_handler)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start_time = time.perf_counter()
        response = await call_next(request)
        latency = time.perf_counter() - start_time

        endpoint = request.url.path
        REQUEST_COUNT.labels(endpoint=endpoint, method=request.method, status_code=response.status_code).inc()
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(latency)

        log_entry = {
            "timestamp": time.time(),
            "method": request.method,
            "path": endpoint,
            "status_code": response.status_code,
            "latency_ms": round(latency * 1000, 2),
            "client_ip": request.client.host if request.client else None,
        }
        logger.info(json.dumps(log_entry))

        return response
