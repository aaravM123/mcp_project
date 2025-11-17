from prometheus_client import Counter, Histogram

router_decision_counter = Counter(
    "mcp_router_decisions_total", "Count routing decisions", ["model"]
)

batch_size_histogram = Histogram("mcp_batch_size", "Histogram of batch sizes")

inference_latency = Histogram(
    "mcp_inference_latency_seconds", "Latency for model inference"
)
