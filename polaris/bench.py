"""Personal bench: your own tasks count before public leaderboards.

Each candidate answers your annotated tasks, an independent judge marks the
answers from 1 to 5, and the router drops models that score below your floor.
Model calls are injected, so the bench runs offline in tests.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Optional

CRITERIA = ("accuracy", "completeness", "clarity", "instruction_following", "usability")
JUDGE_PROMPT = (
    "You are a strict, independent evaluator. Judge the ANSWER against the TASK and "
    "the CRITERIA given by the person who asked, not against an ideal answer you imagine. "
    "Mark each of these from 1 to 5: " + ", ".join(CRITERIA) + ". "
    "Reply ONLY with a JSON object {criterion: mark, ...}."
)


@dataclass
class Task:
    id: str
    profile: str
    prompt: str
    criteria: list = field(default_factory=list)


def parse_verdict(text: str) -> Optional[dict]:
    """A verdict that is incomplete or out of scale is refused, not repaired."""
    try:
        raw = json.loads(text[text.index("{"):text.rindex("}") + 1])
        marks = {c: float(raw[c]) for c in CRITERIA}
    except (ValueError, KeyError, TypeError):
        return None
    return marks if all(1 <= v <= 5 for v in marks.values()) else None


def run(tasks: list[Task], model_ids: list[str], answer: Callable[[str, str], str],
        judge: Callable[[str, str], str]) -> dict:
    """`answer(model_id, prompt)` and `judge(system, user)` both return text.

    A failed call or an unreadable verdict counts as zero: a model that does not
    answer is not a model you can rely on."""
    scores: dict = {}
    for task in tasks:
        for model_id in model_ids:
            entry = scores.setdefault(f"{model_id}|{task.profile}", {"trials": 0, "failures": 0, "total": 0.0})
            entry["trials"] += 1
            try:
                reply = answer(model_id, task.prompt)
                criteria = "\n- ".join(task.criteria) or "(none)"
                marks = parse_verdict(judge(
                    JUDGE_PROMPT, f"TASK:\n{task.prompt}\n\nCRITERIA:\n- {criteria}\n\nANSWER:\n{reply}"))
            except Exception:  # any provider error is a failed trial
                marks = None
            if marks:
                entry["total"] += sum(marks.values()) / len(marks)
            else:
                entry["failures"] += 1
    return scores


def average(scores: dict, model_id: str, profile: str) -> Optional[float]:
    entry = scores.get(f"{model_id}|{profile}")
    return entry["total"] / entry["trials"] if entry and entry["trials"] else None


def passes_bench(scores: dict, model_id: str, profile: str, floor: float) -> bool:
    """A model never tested passes: absence of evidence is not a bad mark."""
    value = average(scores, model_id, profile)
    return value is None or value >= floor
