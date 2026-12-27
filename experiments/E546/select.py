"""Choose independent-confirmation arms from the Phase 11 validation archives."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]


def config(experiment):
    return json.loads((ROOT / "configs" / "experiments" / f"{experiment}.json").read_text())


def summaries(paths):
    grouped = defaultdict(list)
    for path in paths:
        with ZipFile(path) as file:
            for row in json.loads(file.read("screen.json"))["rows"]:
                if row["failure"] is not None:
                    continue
                end = row["curve"][-1]
                grouped[row["task"], row["method"]].append(
                    (end["nll"], end["context"]["distance_ge_4"]["accuracy"], row["logical_bytes"]))
    return {key: tuple(median(column) for column in zip(*rows, strict=True))
            for key, rows in grouped.items() if len(rows) == 3}


def select(baselines, interaction, precision):
    stage = config("E544")
    stages = {"E544": interaction, "E545": precision}
    outputs = {}
    good = []
    anchor = summaries(baselines)
    for experiment, paths in stages.items():
        options = config(experiment)["methods"]
        values = summaries(paths)
        for method, opt in options.items():
            if opt["signal_bits"] >= 32 and opt.get("bits", 4) == 4 and opt.get("threshold", 4) == 4:
                continue
            tasks = ("D3", "D4")
            if any((task, method) not in values for task in tasks):
                continue
            quality = [values[task, method][0] - anchor[task, "D-counter"][0] for task in tasks]
            longer = [anchor[task, "D-counter"][1] - values[task, method][1] for task in tasks]
            packed = max(values[task, method][2] for task in tasks)
            bits = opt.get("bits", 4)
            eligible = max(quality) <= stage["promising_nll_margin"] and max(longer) <= stage["promising_long_distance_margin"]
            card = {"experiment": experiment, "method": method, "nll_gaps": quality, "long_deficits": longer,
                    "logical_bytes": packed, "signal_bits": opt["signal_bits"], "bits": bits,
                    "promising": eligible, "options": opt | {"bits": bits}}
            outputs[f"{experiment}/{method}"] = card
            if eligible:
                good.append(card)
    ranked = sorted(good, key=lambda x: (max(x["nll_gaps"]), max(x["long_deficits"]), x["signal_bits"], x["logical_bytes"],
                                         x["method"]))
    signal = next((card for card in ranked if card["bits"] == 4 and card["signal_bits"] < 32), None)
    state = next((card for card in ranked if card["logical_bytes"] <
                  (signal["logical_bytes"] if signal else 0.95 * anchor["D3", "D-counter"][2])
                  and max(card["nll_gaps"]) <= 0.08 and max(card["long_deficits"]) <= 0.05), None)
    chosen = {}
    if signal is not None:
        chosen["signal-candidate"] = signal["options"]
    if state is not None:
        chosen["state-candidate"] = state["options"]
    plan = config("E546")
    paths = [*baselines, *interaction, *precision]
    return plan | {"methods": chosen, "selection_locked": True, "selection": {
        "signal": signal, "state": state, "screened": outputs,
        "source_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
    }}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--e541", type=Path, required=True, nargs=2)
    parser.add_argument("--e544", type=Path, required=True, nargs=2)
    parser.add_argument("--e545", type=Path, required=True, nargs=1)
    args = parser.parse_args()
    print(json.dumps(select(args.e541, args.e544, args.e545), indent=2))
