"""Live service metrics per model: throughput, uptime, hosts, quantization."""
from __future__ import annotations

import json
import urllib.request
from functools import lru_cache
from typing import Optional

URL = "https://openrouter.ai/api/v1/models/{}/endpoints"
MIN_UPTIME = 95


def summarise(endpoints: list) -> Optional[dict]:
    """Describe the healthy endpoints. Throughput is None when it is not published:
    a host whose speed is unknown is still a host."""
    alive = [e for e in endpoints if (e.get("uptime_last_30m") or 0) > MIN_UPTIME]
    if not alive:
        return None
    return {
        "throughput": max((e["throughput_last_30m"] for e in alive if e.get("throughput_last_30m")), default=None),
        "quantizations": sorted({e["quantization"].lower() for e in alive if e.get("quantization")}),
        "providers": sorted({e["provider_name"] for e in alive if e.get("provider_name")}),
    }


@lru_cache(maxsize=512)
def measure(model_id: str) -> Optional[dict]:
    """Metrics over the last 30 minutes, or None when they cannot be read."""
    try:
        with urllib.request.urlopen(URL.format(model_id), timeout=15) as response:
            return summarise(json.load(response)["data"].get("endpoints", []))
    except (OSError, ValueError, KeyError):
        return None
