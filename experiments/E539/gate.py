"""Apply Phase 10's locked screening thresholds to explicit, matched archives."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile


FAMILIES = {
    "E534": ("A-accumulate", "A-reset"),
    "E535": ("B-identity", "B-lowrank"),
    "E536": ("C-block", "C-matrix"),
    "E537": ("D-round", "D-SR", "D-counter"),
    "E538": ("E-local",),
}


def read(path):
    with ZipFile(path) as archive:
        return json.loads(archive.read("screen.json"))


def measures(row):
    end = row["curve"][-1]
    return {"nll": end["nll"], "initial": row["curve"][0]["nll"],
            "long": end.get("context", {}).get("distance_ge_4"),
            "packed": row["logical_bytes"], "actual": row["actual_bytes"], "rss": row["peak_rss_kib"],
            "seconds": row["training_seconds"], "steps": row["step"], "flops": row["budget"]["estimated_flops"]}


def index(archive):
    return {(r["task"], r["method"], r["seed"]): r for r in archive["rows"]}


def select(inputs, plan):
    timed = {exp: read(pair[0]) for exp, pair in inputs.items()}
    data = {exp: index(read(pair[1])) for exp, pair in inputs.items()}
    reference = timed["E533"]
    for exp, archive in timed.items():
        if archive["seconds"] != reference["seconds"]:
            raise ValueError(f"{exp} uses a different time budget")
    controls = index(reference)
    criterion = plan["criteria"]
    short = reference["short_context"]["distance_ge_4"]["accuracy"]
    records = []
    for exp, methods in FAMILIES.items():
        selected = timed[exp]["selected"]
        candidates = index(timed[exp])
        for method in methods:
            if any(method not in selected[task] for task in plan["tasks"]):
                raise ValueError(f"Screen is incomplete for {method}")
            taskwise = {}
            for task in plan["tasks"]:
                paired = []
                for seed in plan["screening_seeds"]:
                    candidate = measures(candidates[task, method, seed])
                    r0, r2 = (measures(controls[task, name, seed]) for name in ("R0", "R2"))
                    active = r0["initial"] - r0["nll"]
                    ratio = (candidate["initial"] - candidate["nll"]) / active if active > 1e-6 else None
                    r2_gap = (r2["nll"] - candidate["nll"]) / r2["nll"]
                    cheaper = candidate["packed"] < r0["packed"]
                    useful = ratio is not None and ratio >= criterion["r0_gain_fraction"]
                    versus_r2 = r2_gap >= criterion["minimum_r2_relative_improvement"] and cheaper
                    long = candidate["long"]["accuracy"] if task == "D4" else None
                    data_row = measures(data[exp][task, method, seed])
                    data_r0 = measures(data["E533"][task, "R0", seed])
                    feasible = cheaper or data_row["flops"] <= data_r0["flops"]
                    paired.append({"seed": seed, "nll": candidate["nll"], "long_acc": long,
                                   "same_data_seconds": data_row["seconds"], "same_data_nll": data_row["nll"],
                                   "packed": candidate["packed"], "actual": candidate["actual"],
                                   "rss": candidate["rss"], "steps": candidate["steps"],
                                   "r0_gain_fraction": ratio, "r2_relative_gap": r2_gap,
                                   "passes": feasible and (useful or versus_r2) and (long is None or long > short)})
                count = sum(row["passes"] for row in paired)
                taskwise[task] = {"passes": count, "rows": paired,
                                  "median": {key: median(row[key] for row in paired) for key in
                                             ("nll", "packed", "actual", "rss", "same_data_nll", "same_data_seconds")},
                                  "long_acc": median(row["long_acc"] for row in paired) if task == "D4" else None}
            eligible = all(info["passes"] >= criterion["screening_min_seeds"] for info in taskwise.values())
            comparator = method == "C-matrix"
            records.append({"experiment": exp, "method": method, "eligible": eligible and not comparator,
                            "thresholds_met": eligible, "comparison_only": comparator, "tasks": taskwise,
                            "rates": {task: selected[task][method] for task in plan["tasks"]}})
    qualifying = [row for row in records if row["eligible"]]

    def costs(row):
        first, key_copy = (row["tasks"][task] for task in ("D1", "D4"))
        return (first["median"]["nll"], key_copy["median"]["nll"], -key_copy["long_acc"],
                key_copy["median"]["packed"], key_copy["median"]["rss"],
                key_copy["median"]["same_data_seconds"])

    def dominates(left, right):
        paired = list(zip(costs(left), costs(right), strict=True))
        return all(a <= b for a, b in paired) and any(a < b for a, b in paired)

    frontier = [row for row in qualifying if not any(dominates(other, row) for other in qualifying)]
    ordered = sorted(frontier, key=lambda row: (
        -row["tasks"]["D4"]["long_acc"], row["tasks"]["D4"]["median"]["nll"],
        row["tasks"]["D4"]["median"]["packed"], row["method"]))
    representatives = []
    for row in ordered:
        if row["experiment"] not in {chosen["experiment"] for chosen in representatives}:
            representatives.append(row)
    return {"short_d4": short, "records": records, "frontier": [row["method"] for row in ordered],
            "selected": [{key: row[key] for key in ("method", "rates", "experiment")}
                         for row in representatives[:2]]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--archives", type=Path, required=True, help="JSON mapping ID to [same-time ZIP, same-data ZIP]")
    args = p.parse_args()
    inputs = {name: [Path(path) for path in pair] for name, pair in json.loads(args.archives.read_text()).items()}
    plan = json.loads((Path(__file__).resolve().parents[2] / "configs/experiments/E533.json").read_text())
    result = select(inputs, plan)
    result["inputs"] = {}
    for name, pair in inputs.items():
        result["inputs"][name] = []
        for path in pair:
            with path.open("rb") as file:
                result["inputs"][name].append({"path": str(path), "sha256": hashlib.file_digest(file, "sha256").hexdigest()})
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
    print(json.dumps({key: result[key] for key in ("short_d4", "frontier", "selected")}))


if __name__ == "__main__":
    main()
