"""Cost of a whole project, before running it.

An estimate is never a bare number. It carries an orchestration coefficient
calibrated on real runs, a confidence level and a range. Without calibration,
confidence is low and the range is wide.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .catalog import Model
from .router import Constraint, floor_for, route

SCENARIOS = {
    "eco": {"objective": "cost", "tolerance": 0.0},
    "balanced": {"objective": "cost", "tolerance": 0.15},
    "premium": {"objective": "quality", "tolerance": 0.0},
}
BANDS = {"low": (1.0, 5.0), "medium": (0.7, 1.5), "high": (0.85, 1.2)}


@dataclass
class Step:
    name: str
    profile: str = "general"
    level: str = "standard"
    tokens_in: int = 4000
    tokens_out: int = 1000
    repeat: int = 1
    modalities: tuple = ()
    cached_share: float = 0.0  # context re-read on each repetition
    gpu_hours: float = 0.0
    gpu_rate: float = 0.0  # USD per hour


@dataclass
class Line:
    step: str
    model: Optional[str]
    cost: float
    reason: str


@dataclass
class Estimate:
    scenario: str
    lines: list = field(default_factory=list)
    coefficient: float = 1.0  # real cost / planned cost, from past runs
    runs: int = 0  # number of past runs behind the coefficient

    @property
    def cost(self) -> float:
        return sum(line.cost for line in self.lines) * self.coefficient

    @property
    def confidence(self) -> str:
        return "high" if self.runs >= 10 else "medium" if self.runs >= 3 else "low"

    @property
    def range(self) -> tuple[float, float]:
        low, high = BANDS[self.confidence]
        return self.cost * low, self.cost * high

    @property
    def unresolved(self) -> list:
        """Steps no model can serve: reported, never hidden in the total."""
        return [line.step for line in self.lines if line.model is None]


def estimate(models: list[Model], steps: list[Step], scenario: str = "balanced",
             coefficient: float = 1.0, runs: int = 0) -> Estimate:
    result = Estimate(scenario, coefficient=coefficient, runs=runs)
    for s in steps:
        decision = route(models, Constraint(
            profile=s.profile, floor=floor_for(models, s.profile, s.level),
            tokens_in=s.tokens_in, tokens_out=s.tokens_out, modalities=s.modalities,
            cached_share=s.cached_share if s.repeat > 1 else 0.0, **SCENARIOS[scenario],
        ))
        gpu = s.gpu_hours * s.gpu_rate
        if decision.model is None:
            result.lines.append(Line(s.name, None, gpu, decision.reason))
        else:
            result.lines.append(Line(s.name, decision.model.id, decision.cost * s.repeat + gpu, decision.reason))
    return result
