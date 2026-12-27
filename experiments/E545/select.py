"""Carry one low-information signal from E544 into the bit-width experiment."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]


def read(eid):
    return json.loads((ROOT / "configs" / "experiments" / f"{eid}.json").read_text())


def choose(paths):
    current = read("E545")
    selection_plan = read("E544")
    interaction = selection_plan["methods"]
    observations = []
    for path in paths:
        with ZipFile(path) as file:
            observations.extend(json.loads(file.read("screen.json"))["rows"])
    evaluated = {}
    baselines = {}
    for task in current["tasks"]:
        for method in interaction:
            values = [row["curve"][-1] for row in observations
                      if row["task"] == task and row["method"] == method and row["failure"] is None]
            if len(values) == 3:
                evaluated[method, task] = (median(v["nll"] for v in values),
                                          median(v["context"]["distance_ge_4"]["accuracy"] for v in values))
        baselines[task] = evaluated["grad-fp32-T4", task]
    choices = {}
    for method, options in interaction.items():
        if options["signal_bits"] >= 32 or options["rule"] != "counter":
            continue
        if any((method, task) not in evaluated for task in current["tasks"]):
            continue
        nll_gaps = [evaluated[method, task][0] - baselines[task][0] for task in current["tasks"]]
        long_deficits = [baselines[task][1] - evaluated[method, task][1] for task in current["tasks"]]
        loss_margin = selection_plan["promising_nll_margin"]
        long_margin = selection_plan["promising_long_distance_margin"]
        ratio = max(max(nll_gaps) / loss_margin, max(long_deficits) / long_margin)
        choices[method] = {"nll_gaps": nll_gaps, "long_deficits": long_deficits,
                           "meets_screen": ratio <= 1., "worst_normalized_deficit": ratio,
                           "signal_bits": options["signal_bits"]}
    selected = min(choices, key=lambda method: (not choices[method]["meets_screen"],
                                                choices[method]["worst_normalized_deficit"],
                                                choices[method]["signal_bits"], method))
    sources = {"current": interaction["grad-fp32-T4"] | {"lr": current["current_rate"]},
               "selected": interaction[selected]}
    methods = {}
    for source, options in sources.items():
        for bits in current["precisions"]:
            for adjustment in current["adjustments"]:
                threshold = adjustment["threshold"]
                common = threshold == options.get("threshold", 4)
                variant = f"{source}-b{bits}-T{threshold}"
                methods[variant] = options | {"bits": bits, "threshold": threshold,
                                              "lr": options["lr"] * (1 if common else adjustment["rate_multiplier"]),
                                              "common": common, "family": source}
    return current | {"methods": methods, "e544_selected": selected,
                      "e544_candidate_order": choices,
                      "sources_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archives", type=Path, nargs=2)
    args = p.parse_args()
    print(json.dumps(choose(args.archives), indent=2))
