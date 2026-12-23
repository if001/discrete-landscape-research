"""Apply the preregistered E525 extension rules before opening the test split."""

import argparse
import json
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[2]
EXISTING = {"orthogonal-256-8", "pool-gibbs", "pool-joint-gibbs", "group-legacy", "group-composed"}


def improves(gains, criteria):
    return (sum(gain > 0 for gain in gains) >= criteria["seeds_in_same_direction_minimum"]
            and (not criteria["median_improvement_required"] or median(gains) > 0))


def distance(row):
    return row["context"]["distance_ge_4"]["accuracy"]


def decide(runs):
    config = ROOT / "configs" / "experiments"
    criteria = json.loads((config / "phase8-criteria.json").read_text())
    plan = json.loads((config / "E525.json").read_text())
    budget = plan["forward_budgets"][0]
    summary = {}
    short = {}
    for run in runs:
        for task in ("D3", "D4"):
            path = run / f"{task}-short-validation.json"
            if path.exists():
                score = max(row["distance_ge_4"]["accuracy"] for row in json.loads(path.read_text()).values())
                if task in short and short[task] != score:
                    raise ValueError(f"Inconsistent short-context results for {task}")
                short[task] = score
        payload = json.loads((run / "summary.json").read_text())
        if payload["test_evaluated"]:
            raise ValueError(f"Expected a blinded run: {run}")
        for row in payload["results"]:
            method = row["method"]
            if method not in EXISTING and not method.startswith("compact"):
                continue
            task, seed = row["dataset"], row["seed"]
            seeds = summary.setdefault(task, {}).setdefault(method, {})
            if seed in seeds:
                raise ValueError(f"Duplicate validation record: {task} {method} {seed}")
            seeds[seed], = (value for value in row["validation"] if value["forwards"] == budget)

    result = {}
    for task in plan["datasets"]:
        methods = summary[task]
        seeds = plan["seeds"]
        if len(seeds) < criteria["seeds_minimum"] or any(set(rows) != set(seeds) for rows in methods.values()):
            raise ValueError(f"Incomplete confirmation seeds for {task}")
        existing = sorted(EXISTING.intersection(methods))
        reference = min(existing, key=lambda method: mean(row["nll"] for row in methods[method].values()))
        ref_nll = [methods[reference][seed]["nll"] for seed in seeds]
        distance_reference = None
        if task in ("D3", "D4"):
            distance_reference = max(existing, key=lambda method: mean(map(distance, methods[method].values())))
        comparison = {}
        for method, rows in methods.items():
            if not method.startswith("compact") or method.endswith("-reset"):
                continue
            nll = [rows[seed]["nll"] for seed in seeds]
            rel = 1 - mean(nll) / mean(ref_nll)
            differences = [base - new for base, new in zip(ref_nll, nll, strict=True)]
            passed = rel >= criteria["matched_validation_nll_relative_gain"] and improves(differences, criteria)
            values = {"nll": nll, "relative_nll_gain": rel, "paired_nll_gain": differences}
            if distance_reference is not None:
                acc = [distance(rows[seed]) for seed in seeds]
                prior_acc = [distance(methods[distance_reference][seed]) for seed in seeds]
                gain = [new - base for new, base in zip(acc, prior_acc, strict=True)]
                short_gain = [value - short[task] for value in acc]
                limit = criteria["distance_ge_4_validation_accuracy_gain"]
                passed = passed and all(mean(g) >= limit and improves(g, criteria) for g in (gain, short_gain))
                values.update(distance_accuracy=acc, distance_reference=prior_acc, distance_short=short[task],
                              distance_gain=gain, distance_short_gain=short_gain)
            comparison[method] = {**values, "eligible": passed}
        eligible = [method for method, row in comparison.items() if row["eligible"]]
        winner = max(eligible, key=lambda method: comparison[method]["relative_nll_gain"]) if eligible else None
        result[task] = {"reference": reference, "reference_nll": ref_nll, "distance_reference": distance_reference, "seeds": seeds,
                        "methods": comparison, "extend": winner}
    return {"forward_budget": budget, "datasets": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(decide(args.runs), indent=2, allow_nan=False))
