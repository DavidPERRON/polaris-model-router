"""Model selection under constraints.

Performance is a constraint, never an adjustment variable. A capability floor is
set first; among the models that clear it, cost (or time) is minimised. A
tolerance lets a better model win when it costs only marginally more.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from .bench import passes_bench
from .catalog import Model

LEVELS = {"low": 0.50, "standard": 0.75, "high": 0.90, "max": 1.0}
DEGRADED = frozenset({"int4", "int8", "fp4", "fp6", "nf4", "q4", "q8"})

# model id -> {"throughput": float, "providers": [...], "quantizations": [...]} or None
Metrics = Callable[[str], Optional[dict]]


@dataclass
class Constraint:
    profile: str
    floor: float  # minimum capability index for the profile
    objective: str = "cost"  # cost | time | quality
    tokens_in: int = 4000
    tokens_out: int = 1000
    max_cost: Optional[float] = None  # USD for this call
    tolerance: float = 0.15  # extra cost accepted for a better model
    modalities: tuple = ()
    cached_share: float = 0.0
    allow_batch: bool = False
    allow_free: bool = False
    exclude: tuple = ()
    local_only: bool = False  # data must not leave the machine
    providers: frozenset = frozenset()  # if set, one of these must host the model
    refuse_quantized: bool = False
    bench_floor: Optional[float] = None  # minimum score, 1 to 5, on your own bench
    bench_scores: Optional[dict] = None


@dataclass
class Decision:
    model: Optional[Model]
    candidates: list
    reason: str
    cost: Optional[float] = None
    cheapest: Optional[float] = None  # lowest cost that clears the floor


def floor_for(models: list[Model], profile: str, level: str) -> float:
    """Turn a readable level into a number, calibrated on the current catalogue."""
    scores = sorted(s for s in (m.score(profile) for m in models) if s is not None)
    if not scores:
        raise ValueError(f"no measured model for profile {profile!r}")
    return scores[int(LEVELS[level] * (len(scores) - 1))]


def eligible(models: list[Model], c: Constraint, metrics: Optional[Metrics] = None) -> list[Model]:
    """Models that satisfy every hard constraint."""
    if c.local_only:
        return []
    kept = []
    for m in models:
        score = m.score(c.profile)
        if m.id in c.exclude:
            continue
        if m.variant == "batch" and not c.allow_batch:
            continue
        if m.variant == "free" and not c.allow_free:
            continue
        if score is None or score < c.floor:
            continue
        if m.context < c.tokens_in + c.tokens_out:
            continue
        if not set(c.modalities) <= set(m.modalities):
            continue
        if c.max_cost is not None and m.cost(c.tokens_in, c.tokens_out, c.cached_share) > c.max_cost:
            continue
        if c.bench_floor is not None and not passes_bench(c.bench_scores or {}, m.id, c.profile, c.bench_floor):
            continue
        if c.providers or c.refuse_quantized:
            # What cannot be verified is refused, not assumed.
            info = metrics(m.id) if metrics else None
            if not info:
                continue
            if c.providers and not c.providers & set(info.get("providers", ())):
                continue
            if c.refuse_quantized and DEGRADED & set(info.get("quantizations", ())):
                continue
        kept.append(m)
    return kept


def route(models: list[Model], c: Constraint, metrics: Optional[Metrics] = None) -> Decision:
    """Choose a model and say why."""
    if c.local_only:
        return Decision(None, [], "data stays on this machine: no remote model is admissible")
    found = eligible(models, c, metrics)
    if not found:
        return Decision(None, [], f"no model clears the floor {c.floor} for {c.profile} under these constraints")

    cost = {m.id: m.cost(c.tokens_in, c.tokens_out, c.cached_share) for m in found}
    cheapest = min(cost.values())
    by_cost = sorted(found, key=lambda m: cost[m.id])

    if c.objective == "quality":
        ranked = sorted(found, key=lambda m: (-m.score(c.profile), cost[m.id]))
        return Decision(ranked[0], ranked, "highest capability under constraints", cost[ranked[0].id], cheapest)

    note = ""
    if c.objective == "time":
        speed = {m.id: (metrics(m.id) or {}).get("throughput") for m in by_cost[:12]} if metrics else {}
        measured = [m for m in by_cost if speed.get(m.id)]
        if measured:
            ranked = sorted(measured, key=lambda m: (-speed[m.id], cost[m.id]))
            best = ranked[0]
            return Decision(best, ranked, f"fastest measured ({speed[best.id]:.0f} tokens/s)", cost[best.id], cheapest)
        note = " (speed not measurable, fell back to cost)"

    ceiling = cheapest * (1 + c.tolerance)
    best = max((m for m in by_cost if cost[m.id] <= ceiling), key=lambda m: m.score(c.profile))
    if best.id == by_cost[0].id:
        reason = "cheapest model above the floor"
    else:
        extra = (cost[best.id] / cheapest - 1) * 100 if cheapest else 0
        reason = f"better model for {extra:.0f}% more (tolerance {c.tolerance * 100:.0f}%)"
    return Decision(best, by_cost, reason + note, cost[best.id], cheapest)
