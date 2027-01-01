"""Command line: `python -m polaris route` and `python -m polaris estimate`."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import catalog, metrics
from .estimate import SCENARIOS, Step, estimate
from .router import LEVELS, Constraint, floor_for, route


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="polaris", description=__doc__)
    parser.add_argument("--sample", action="store_true", help="use the bundled fictional catalogue (offline)")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("route", help="choose a model for one call")
    r.add_argument("--profile", choices=catalog.PROFILES, default="general")
    r.add_argument("--level", choices=LEVELS, default="standard")
    r.add_argument("--objective", choices=("cost", "time", "quality"), default="cost")
    r.add_argument("--in", dest="tokens_in", type=int, default=4000)
    r.add_argument("--out", dest="tokens_out", type=int, default=1000)
    e = sub.add_parser("estimate", help="price a project plan before running it")
    e.add_argument("plan", type=Path)
    args = parser.parse_args(argv)

    try:
        return _run(args, catalog.load(catalog.SAMPLE if args.sample else None))
    except ValueError as error:  # e.g. the catalogue no longer measures this profile
        print(f"polaris: {error}", file=sys.stderr)
        return 1


def _run(args, models) -> int:
    if args.command == "route":
        floor = floor_for(models, args.profile, args.level)
        decision = route(models, Constraint(
            args.profile, floor, args.objective, args.tokens_in, args.tokens_out,
        ), None if args.sample else metrics.measure)
        if decision.model is None:
            print(decision.reason)
            return 1
        print(f"{decision.model.id}\n  why       {decision.reason}\n  floor     {floor:g} ({args.level}, {args.profile})"
              f"\n  score     {decision.model.score(args.profile):g}\n  cost      ${decision.cost:.5f} per call"
              f"\n  eligible  {len(decision.candidates)} models")
        return 0

    steps = [Step(**s) for s in json.loads(args.plan.read_text())["steps"]]
    for scenario in SCENARIOS:
        est = estimate(models, steps, scenario)
        low, high = est.range
        print(f"{scenario:9} ${est.cost:.4f}  range ${low:.4f} to ${high:.4f}  confidence {est.confidence}")
        for line in est.lines:
            print(f"    {line.step:22} {line.model or 'NO MODEL':28} ${line.cost:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
