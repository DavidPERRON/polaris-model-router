# Polaris: a model router where quality is a constraint

Polaris picks the **cheapest language model that is good enough** for a task, says why, and prices a whole project before you run it.

Many teams either send everything to the most expensive model or cut costs and discover the quality loss later. Polaris sets a measured quality floor first. Only the models that clear it compete on price.

Plain Python, no runtime dependency, no API key needed to choose a model.

## Try it in one minute

Requires Python 3.12 or later.

```bash
git clone https://github.com/DavidPERRON/polaris-model-router.git
cd polaris-model-router
python -m polaris --sample route --profile code --level high
```

```
acme/large
  why       cheapest model above the floor
  floor     60 (high, code)
  score     62
  cost      $0.02700 per call
  eligible  2 models
```

`--sample` uses a bundled catalogue of fictional vendors, so the demo works offline. Remove it to use today's real prices and scores from OpenRouter's public model list.

Price a five-step project in three scenarios:

```bash
python -m polaris --sample estimate examples/report.json
```

## What it decides

| Module | Role |
|---|---|
| `router` | Applies hard constraints, then optimises cost, speed or quality |
| `estimate` | Prices a multi-step plan, with a range and a confidence level |
| `bench` | Scores models on your own tasks with an independent judge, before public leaderboards |
| `catalog` | Reads live prices, context windows and capability indices |
| `metrics` | Reads hosts, quantization and, when published, throughput |

Profiles: `general`, `analysis`, `writing`, `code`, `agent`, `finance`, `legal`.

## Design choices

- **Refuse what cannot be verified.** If you require specific hosts and the host is unknown, the model is excluded. It is never assumed compliant.
- **Local means local.** With `local_only`, no remote model is returned, whatever its price.
- **Every decision carries its reason**, including refusals.
- **An estimate is never a bare number.** Until it has been calibrated on real runs, the range is wide and confidence is marked low.
- **A failed answer scores zero** on the bench. A model that does not reply is not a reliable model.
- **Never mix two scales.** When a benchmark publisher renames an index, one index is chosen for the whole catalogue.

## Use it from Python

```python
from polaris import catalog, metrics
from polaris.router import Constraint, floor_for, route

models = catalog.load()
decision = route(
    models,
    Constraint(
        profile="finance",
        floor=floor_for(models, "finance", "high"),
        providers=frozenset({"Google", "Amazon Bedrock"}),
        tokens_in=20_000,
        tokens_out=2_000,
    ),
    metrics.measure,
)
print(decision.model.id if decision.model else "none", "|", decision.reason)
```

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests run offline.

## Limits

- Polaris chooses a model. It does not call it: you plug in your own client.
- Capability scores come from third parties relayed by OpenRouter. As of 1 January 2027 that list no longer fills in an agentic index, so the `agent` profile returns an explained error on live data.
- OpenRouter's public endpoint did not return throughput on that date. The `time` objective then falls back to cost and says so.
- `refuse_quantized` drops models served in a known low precision. Hosts that do not state their precision are kept.
- A host's name does not prove where data is processed. Check the provider's terms.

## Background

This is the decision core of Polaris, a larger private workstation I use daily, rewritten in English as a standalone package. I define the requirements, the architecture and the acceptance tests. The code is written with AI coding agents under my review.

[David Perron](https://github.com/DavidPERRON), [Aequitas Consultus](https://www.aequitus.net). MIT licence.
