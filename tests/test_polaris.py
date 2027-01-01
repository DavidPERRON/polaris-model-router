"""Offline tests on a fictional catalogue."""
import json
from pathlib import Path

import pytest

from polaris import bench, catalog, metrics
from polaris.__main__ import main
from polaris.estimate import Step, estimate
from polaris.router import LEVELS, Constraint, eligible, floor_for, route

PLAN = Path(__file__).parent.parent / "examples" / "report.json"


@pytest.fixture(scope="module")
def models():
    return catalog.load(catalog.SAMPLE)


def by_id(models, model_id):
    return next(m for m in models if m.id == model_id)


# catalogue

def test_variable_price_routers_are_dropped(models):
    assert not any(m.id.startswith("openrouter/") for m in models)


def test_cache_discount_applies_only_when_the_provider_has_one(models):
    cached, plain = by_id(models, "acme/large"), by_id(models, "delta/coder")
    assert cached.cost(100_000, 0, 0.8) < cached.cost(100_000, 0)
    assert plain.cost(100_000, 0, 0.8) == plain.cost(100_000, 0)


def entry(model_id, **indices):
    return {"id": model_id, "pricing": {"prompt": "0.000001", "completion": "0.000001"}, "context_length": 9000,
            "benchmarks": {"artificial_analysis": indices}}


def write_catalog(path, *entries):
    path.write_text(json.dumps({"data": list(entries)}))
    return catalog.load(path)


def test_renamed_index_is_followed_without_mixing_scales(tmp_path):
    new = entry("a/new", coding_index=None, coding_agent_index=40)
    old = entry("b/old", coding_index=90)
    models = write_catalog(tmp_path / "c.json", new, old)
    assert {m.id: m.score("code") for m in models} == {"a/new": 40, "b/old": None}


def test_retired_index_is_an_explained_error(tmp_path, monkeypatch, capsys):
    path = tmp_path / "c.json"
    write_catalog(path, entry("a/new", intelligence_index=40, agentic_index=None))
    monkeypatch.setattr(catalog, "SAMPLE", path)
    assert main(["--sample", "route", "--profile", "agent"]) == 1
    assert "no measured model for profile 'agent'" in capsys.readouterr().err


def test_stale_cache_survives_a_network_failure(tmp_path, monkeypatch):
    cache = tmp_path / "catalog.json"
    cache.write_text(catalog.SAMPLE.read_text())
    monkeypatch.setattr(catalog, "CACHE", cache)

    def offline():
        raise OSError("offline")

    monkeypatch.setattr(catalog, "_download", offline)
    assert catalog.load(refresh=True)


# router

def test_floor_is_never_broken(models):
    found = eligible(models, Constraint("code", 50))
    assert found and all(m.score("code") >= 50 for m in found)


def test_unrated_model_is_never_chosen_even_if_cheapest(models):
    assert "epsilon/unrated" not in {m.id for m in eligible(models, Constraint("general", 0))}


def test_free_and_batch_need_consent(models):
    assert {m.variant for m in eligible(models, Constraint("code", 0))} == {"standard"}
    opened = eligible(models, Constraint("code", 0, allow_free=True, allow_batch=True))
    assert {m.variant for m in opened} == {"standard", "free", "batch"}


def test_tolerance_buys_a_better_model(models):
    assert route(models, Constraint("general", 30, tolerance=0.0)).model.id == "acme/small"
    decision = route(models, Constraint("general", 30, tolerance=0.15))
    assert decision.model.id == "cirrus/flash" and "more" in decision.reason


def test_quality_objective_takes_the_best_score(models):
    assert route(models, Constraint("code", 0, "quality")).model.id == "acme/large"


def test_time_objective_uses_measured_speed(models):
    speed = lambda i: {"throughput": 900.0 if i == "borealis/pro" else 50.0}
    assert route(models, Constraint("general", 30, "time"), speed).model.id == "borealis/pro"


def test_time_objective_admits_when_it_cannot_measure(models):
    assert "fell back to cost" in route(models, Constraint("general", 30, "time"), lambda i: None).reason


def test_context_and_modality_and_budget_are_hard_limits(models):
    assert all(m.context >= 300_000 for m in eligible(models, Constraint("general", 0, tokens_in=300_000, tokens_out=0)))
    assert all("image" in m.modalities for m in eligible(models, Constraint("general", 0, modalities=("image",))))
    assert all(m.cost(4000, 1000) <= 0.002 for m in eligible(models, Constraint("general", 0, max_cost=0.002)))


def test_local_only_refuses_every_remote_model(models):
    decision = route(models, Constraint("general", 0, local_only=True))
    assert decision.model is None and "stays on this machine" in decision.reason


def test_hosting_that_cannot_be_verified_is_refused(models):
    c = Constraint("general", 0, providers=frozenset({"Host EU"}))
    assert eligible(models, c) == []
    hosts = lambda i: {"providers": ["Host EU"] if i == "acme/small" else ["Elsewhere"]}
    assert [m.id for m in eligible(models, c, hosts)] == ["acme/small"]


def test_quantized_endpoints_can_be_refused(models):
    c = Constraint("general", 0, refuse_quantized=True)
    info = lambda i: {"quantizations": ["fp16", "int4"] if i.startswith("acme/") else ["fp16"]}
    found = eligible(models, c, info)
    assert found and not any(m.id.startswith("acme/") for m in found)


def test_impossible_floor_gives_an_explained_refusal(models):
    decision = route(models, Constraint("general", 999))
    assert decision.model is None and "no model clears" in decision.reason


def test_levels_are_ordered(models):
    floors = [floor_for(models, "code", level) for level in LEVELS]
    assert floors == sorted(floors)


# metrics

def test_unhealthy_endpoints_are_ignored():
    fast_but_down = {"throughput_last_30m": 900, "uptime_last_30m": 60, "provider_name": "A"}
    steady = {"throughput_last_30m": 80, "uptime_last_30m": 99.9, "provider_name": "B", "quantization": "FP16"}
    assert metrics.summarise([fast_but_down, steady]) == {"throughput": 80, "quantizations": ["fp16"], "providers": ["B"]}
    assert metrics.summarise([fast_but_down]) is None


def test_host_is_known_even_when_speed_is_not_published():
    endpoint = {"throughput_last_30m": None, "uptime_last_30m": 100, "provider_name": "Host EU"}
    assert metrics.summarise([endpoint]) == {"throughput": None, "quantizations": [], "providers": ["Host EU"]}


# estimate

def test_scenarios_are_ordered_by_cost(models):
    steps = [Step(**s) for s in json.loads(PLAN.read_text())["steps"]]
    eco, balanced, premium = (estimate(models, steps, s).cost for s in ("eco", "balanced", "premium"))
    assert eco <= balanced <= premium


def test_range_narrows_with_real_runs(models):
    def width(runs):
        low, high = estimate(models, [Step("a")], runs=runs).range
        return high - low
    assert width(0) > width(3) > width(10)


def test_unservable_step_is_reported_and_gpu_still_counted(models):
    est = estimate(models, [Step("huge", tokens_in=9_000_000, gpu_hours=2, gpu_rate=0.5)])
    assert est.unresolved == ["huge"] and est.cost == pytest.approx(1.0)


# bench

GOOD = json.dumps({c: 5 for c in bench.CRITERIA})


def test_bench_failure_counts_as_zero_and_excludes_the_model(models):
    def answer(model_id, prompt):
        if model_id == "acme/small":
            raise TimeoutError
        return "ok"

    tasks = [bench.Task("t1", "general", "Summarise this."), bench.Task("t2", "general", "Compare these.")]
    scores = bench.run(tasks, ["acme/small", "cirrus/flash"], answer, lambda system, user: GOOD)
    assert bench.average(scores, "acme/small", "general") == 0
    assert bench.average(scores, "cirrus/flash", "general") == 5
    chosen = route(models, Constraint("general", 30, tolerance=0.0, bench_floor=3.5, bench_scores=scores))
    assert chosen.model.id == "cirrus/flash"


@pytest.mark.parametrize("text", ["no json", "{}", '{"accuracy": 5}', GOOD.replace("5", "9"), "[1, 2]"])
def test_bad_verdicts_are_refused(text):
    assert bench.parse_verdict(text) is None


# command line

def test_cli_runs_offline(capsys):
    assert main(["--sample", "route", "--profile", "code", "--level", "high"]) == 0
    assert main(["--sample", "estimate", str(PLAN)]) == 0
    out = capsys.readouterr().out
    assert "why" in out and "confidence low" in out
