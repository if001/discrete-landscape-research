"""Lock the small signal-by-transition comparison using validation only."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]


def config(eid):
    return json.loads((ROOT / "configs" / "experiments" / f"{eid}.json").read_text())


def read(path):
    with ZipFile(path) as archived:
        return json.loads(archived.read("screen.json"))["rows"]


def summarize(rows):
    grouped = {}
    for row in rows:
        if row["failure"] is None:
            key = (row["method"], row["task"], row["lr"])
            grouped.setdefault(key, []).append(row["curve"][-1])
    return {key: {"nll": median(v["nll"] for v in data),
                  "long": median(v["context"]["distance_ge_4"]["accuracy"] for v in data)}
            for key, data in grouped.items() if len(data) == 3}


def selection(fixed, matched, screening):
    cfg, e543 = config("E544"), config("E543")
    task_names = cfg["tasks"]
    signal = summarize(read(screening))
    transitions = summarize(read(fixed) + ([] if matched is None else read(matched)))
    base = e543["fixed_rate"]
    baseline = {task: signal["grad-fp32", task, base] for task in task_names}
    evaluated = []
    for mode, rate in sorted({(mode, rate) for mode, _, rate in signal}):
        if mode == "grad-fp32" or any((mode, task, rate) not in signal for task in task_names):
            continue
        rows = {task: signal[mode, task, rate] for task in task_names}
        gaps = [rows[task]["nll"]-baseline[task]["nll"] for task in task_names]
        context_gaps = [baseline[task]["long"]-rows[task]["long"] for task in task_names]
        evaluated.append({"method": mode, "rate": rate, "nll_gaps": gaps, "context_gaps": context_gaps,
                          "bits": e543["methods"][mode]["signal_bits"],
                          "promising": max(gaps) <= cfg["promising_nll_margin"] and
                                       max(context_gaps) <= cfg["promising_long_distance_margin"]})
    priority = lambda row: (row["bits"], max(row["nll_gaps"]), max(row["context_gaps"]), row["method"], row["rate"])
    leaders = []
    for row in sorted((r for r in evaluated if r["promising"]), key=priority):
        if row["method"] not in {r["method"] for r in leaders}:
            leaders.append(row)
        if len(leaders) == 2:
            break
    boundary = min((r for r in evaluated if not r["promising"] and r["method"] not in {x["method"] for x in leaders}),
                   key=lambda r: (max(r["nll_gaps"]), max(r["context_gaps"]), r["bits"]), default=None)
    signals = [{"method":"grad-fp32","rate":base}, *leaders, *([boundary] if boundary else [])]
    alternatives = sorted({name for name, _, _ in transitions if name in ("counter-T2", "counter-T7")})
    scores = {}
    for name in alternatives:
        scores[name] = sum(min(v["nll"] for (candidate, t, _), v in transitions.items() if candidate == name and task == t)
                           for task in task_names)
    threshold = int(min(scores, key=scores.get).removeprefix("counter-T"))
    methods = {}
    for signal_choice in signals:
        mode = signal_choice["method"]
        for suffix, rule, count in (("immediate", "immediate", 1), ("T4", "counter", 4),
                                    (f"T{threshold}", "counter", threshold)):
            methods[f"{mode}-{suffix}"] = e543["methods"][mode] | {
                "rule": rule, "threshold": count, "lr": signal_choice["rate"], "source": mode}
    assert len(methods) <= cfg["max_conditions"]
    paths = [fixed, screening] + ([] if matched is None else [matched])
    return cfg | {"methods": methods, "selection": {"evaluated": evaluated, "signals": signals,
                  "alternative_threshold": threshold, "source_sha256": {
                      p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--e542-fixed", required=True, type=Path)
    cli.add_argument("--e542-matched", type=Path)
    cli.add_argument("--e543-screen", required=True, type=Path)
    args = cli.parse_args()
    print(json.dumps(selection(args.e542_fixed, args.e542_matched, args.e543_screen), indent=2))
