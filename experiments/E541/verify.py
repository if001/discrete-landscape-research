"""Compare regenerated validation outcomes with archived Phase 10 runs."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import torch


REFERENCES = {
    "baseline-d4": ("E537", "E537-equal-data-20261226T052112Z_130e7821.zip"),
    "legacy-d3": ("E539", "E539-D3-equal-data-20261226T062527Z_ab38f117.zip"),
    "legacy-d4": ("E539", "E539-D4-equal-data-20261226T064643Z_35a11e00.zip"),
}


def index(zipped):
    rows = json.loads(zipped.read("screen.json"))["rows"]
    return {(row["task"], row["method"], row["seed"], row["lr"]): row for row in rows}


def compare(current, past):
    rows = []
    with ZipFile(current) as new, ZipFile(past) as old:
        prior = index(old)
        for key, row in index(new).items():
            if key not in prior:
                continue
            earlier = prior[key]
            a, b = row["curve"][-1], earlier["curve"][-1]
            state_matches = None
            if row["method"] in ("D-counter", "D-SR", "D-round"):
                def state(archive, record):
                    buffer = io.BytesIO(archive.read(record["run_id"] + "/checkpoint.pt"))
                    return torch.load(buffer, weights_only=True, map_location="cpu")["model"]
                previous, fresh = state(old, earlier), state(new, row)
                state_matches = {
                    family: previous[family].keys() == fresh[family].keys() and
                    all(torch.equal(previous[family][name], fresh[family][name]) for name in previous[family])
                    for family in ("codes", "counters")
                }
                state_matches["rounding_rng"] = torch.equal(previous["rounding_rng"], fresh["rounding_rng"])
            rows.append({"task": key[0], "method": key[1], "seed": key[2], "rate": key[3],
                         "steps": row["step"], "current_run": row["run_id"], "reference_run": earlier["run_id"],
                         "nll_abs_difference": abs(a["nll"] - b["nll"]),
                         "long_accuracy_abs_difference": abs(a["context"]["distance_ge_4"]["accuracy"] -
                                                              b["context"]["distance_ge_4"]["accuracy"]),
                         "state_matches": state_matches})
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive-runs", type=Path, required=True)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = []
    for stage, (eid, old) in REFERENCES.items():
        new = sorted((args.drive_runs / "E541").glob(f"E541-{stage}-*.zip"))[-1]
        results.extend(compare(new, args.drive_runs / eid / old))
    assert len(results) == 15, (len(results), results)
    with args.output.open("x") as out:
        json.dump(results, out, indent=2)
    assert all(row["nll_abs_difference"] <= 2e-6 and row["long_accuracy_abs_difference"] <= 1e-9
               and (row["state_matches"] is None or all(row["state_matches"].values()))
               for row in results), "Phase 10 trajectory changed; inspect the saved comparison before proceeding"
    print("Verified", len(results), "matching Phase 10 validation runs")
