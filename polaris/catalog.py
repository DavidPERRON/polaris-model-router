"""Normalised model catalogue with a local cache.

Prices, context windows and capability indices come from OpenRouter's public
model list. No opinion about a model's quality is hard-coded here: when the
catalogue changes, the decisions change.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

URL = "https://openrouter.ai/api/v1/models"
HOME = Path(os.environ.get("POLARIS_HOME", Path.home() / ".polaris"))
CACHE = HOME / "catalog.json"
MAX_AGE = 24 * 3600
SAMPLE = Path(__file__).parent / "data" / "sample_catalog.json"

# task profile -> capability indices that measure it, in order of preference.
# Publishers rename and retire indices. One index is picked per catalogue, never
# per model: scores from two different scales must not be ranked together.
PROFILES = {
    "analysis": ("intelligence_index",),
    "writing": ("intelligence_index",),
    "general": ("intelligence_index",),
    "code": ("coding_agent_index", "coding_index"),
    "agent": ("agentic_index",),
    "finance": ("finance_and_accounting_index",),
    "legal": ("legal_index",),
}


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    price_in: float  # USD per million input tokens
    price_out: float  # USD per million output tokens
    price_cached: Optional[float]
    context: int
    scores: dict  # profile -> capability, only where measured
    modalities: tuple
    variant: str  # standard | batch | free

    def score(self, profile: str) -> Optional[float]:
        return self.scores.get(profile)

    def cost(self, tokens_in: int, tokens_out: int, cached_share: float = 0.0) -> float:
        """USD for one call. `cached_share` is the part of the input re-read from
        the prompt cache. A provider with no cache price gets no assumed discount."""
        if cached_share and self.price_cached is not None:
            fresh = tokens_in * (1 - cached_share) * self.price_in
            inbound = fresh + tokens_in * cached_share * self.price_cached
        else:
            inbound = tokens_in * self.price_in
        return (inbound + tokens_out * self.price_out) / 1e6


def _indices(raw: dict) -> dict:
    return (raw.get("benchmarks") or {}).get("artificial_analysis") or {}


def _pick_indices(raw: list) -> dict:
    """For each profile, the first index this catalogue actually fills in."""
    filled = {key for m in raw for key, value in _indices(m).items() if value is not None}
    return {p: next((k for k in keys if k in filled), None) for p, keys in PROFILES.items()}


def _normalise(raw: dict, picked: dict) -> Optional[Model]:
    model_id = raw["id"]
    if model_id.startswith("openrouter/"):
        return None  # a router delegates to other models: never a choice in itself
    pricing = raw.get("pricing") or {}
    try:
        price_in = float(pricing.get("prompt", -1)) * 1e6
        price_out = float(pricing.get("completion", -1)) * 1e6
    except (TypeError, ValueError):
        return None
    if price_in < 0 or price_out < 0:
        return None  # variable price: cannot be compared
    cached = pricing.get("input_cache_read")
    indices = _indices(raw)
    suffix = model_id.rpartition(":")[2]
    return Model(
        id=model_id,
        name=raw.get("name", model_id),
        price_in=price_in,
        price_out=price_out,
        price_cached=float(cached) * 1e6 if cached else None,
        context=int(raw.get("context_length") or 0),
        scores={p: indices[k] for p, k in picked.items() if k and indices.get(k) is not None},
        modalities=tuple((raw.get("architecture") or {}).get("input_modalities") or ()),
        variant=suffix if suffix in ("free", "batch") else "standard",
    )


def _download() -> list:
    with urllib.request.urlopen(URL, timeout=30) as response:
        return json.load(response)["data"]


def load(path: Optional[Path] = None, refresh: bool = False) -> list[Model]:
    """Load from an explicit file, the local cache, or the network.

    If the network fails, a stale cache is used rather than nothing."""
    if path is not None:
        raw = json.loads(Path(path).read_text())["data"]
    else:
        stale = not CACHE.exists() or time.time() - CACHE.stat().st_mtime > MAX_AGE
        if refresh or stale:
            try:
                raw = _download()
                HOME.mkdir(parents=True, exist_ok=True)
                CACHE.write_text(json.dumps({"data": raw}))
            except OSError:
                if not CACHE.exists():
                    raise
                raw = json.loads(CACHE.read_text())["data"]
        else:
            raw = json.loads(CACHE.read_text())["data"]
    picked = _pick_indices(raw)
    return [m for m in (_normalise(r, picked) for r in raw) if m is not None]
