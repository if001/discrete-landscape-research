"""Evaluate paired gap reduction and lock the E526 confirmation results."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


REFERENCE = "orthogonal-256-8"
PHASE8_COMPACT = "compact-joint-gibbs"
MATCHED_ARMS = ("orthogonal-uniform", "iid-gibbs")


def load_summary(path):
    return json.loads((path / "summary.json").read_text())


def compare(fixed, confirmation, config):
    old = {}
    for path in fixed:
        for row in load_summary(path):
            nll = row["historical_nll"]
            old[row["dataset"], row["seed"]] = nll[PHASE8_COMPACT] - nll[REFERENCE]
    by_key = defaultdict(dict)
    for path in confirmation:
        for row in load_summary(path):
            budget = config["confirm_forwards"]
            valid, = [v for v in row["validation"] if v["forwards"] == budget]
            key = row["dataset"], row["l0"], row["queries"], row["seed"]
            if row["arm"] in by_key[key]:
                raise ValueError(f"Duplicate confirmation arm: {key}")
            by_key[key][row["arm"]] = (valid["nll"], row["in_l2_range"])
    groups = defaultdict(list)
    for (task, l0, count, seed), arms in sorted(by_key.items()):
        baseline, compact = (arms[name] for name in MATCHED_ARMS)
        original = old[task, seed]
        gap = compact[0] - baseline[0]
        overlap = min(compact[1], baseline[1])
        groups[task, l0, count].append({
            "seed": seed, "e525_gap": original, "matched_gap": gap,
            "absolute_gap_reduction": 1-abs(gap)/abs(original) if abs(original)>1e-8 else None,
            "minimum_in_l2_range": overlap, "methods": {name: val for name, (val, _) in arms.items()},
        })
    result = []
    for (task, l0, count), rows in groups.items():
        if {r["seed"] for r in rows} != set(config["seeds"]):
            raise ValueError("Expected complete paired confirmation seeds")
        gains = [r["absolute_gap_reduction"] for r in rows if r["absolute_gap_reduction"] is not None]
        matched = sum(r["minimum_in_l2_range"] >= config["minimum_paired_overlap"] for r in rows)
        qualifies = (len(gains) == len(rows) == matched and
                     sum(g > 0 for g in gains) >= config["minimum_agreeing_seeds"] and
                     median(gains) >= config["median_gap_reduction"])
        result.append({"dataset": task, "l0": l0, "queries": count, "seeds": rows,
                       "mean_e525_gap": mean(r["e525_gap"] for r in rows),
                       "mean_matched_gap": mean(r["matched_gap"] for r in rows),
                       "median_gain": median(gains) if gains else None, "matched_seed_count": matched,
                       "passes_initial_h38_threshold": qualifies})
    return {"forward_budget":config["confirm_forwards"], "sources":[p.name for p in confirmation], "results":result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, nargs="+", required=True)
    parser.add_argument("--confirmation", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    cfg=json.loads((root/"configs/experiments/E526.json").read_text())
    print(json.dumps(compare(args.fixed,args.confirmation,cfg),indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
