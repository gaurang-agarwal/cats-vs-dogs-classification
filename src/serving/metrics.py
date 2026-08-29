"""Prometheus metrics for the inference service."""
from prometheus_client import Counter, Histogram, CONTENT_TYPE_LATEST, generate_latest

REQUEST_COUNT = Counter(
    "inference_requests_total",
    "Total number of requests received",
    ["endpoint", "method", "status_code"],
)

REQUEST_LATENCY = Histogram(
    "inference_request_latency_seconds",
    "Request latency in seconds",
    ["endpoint"],
)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
