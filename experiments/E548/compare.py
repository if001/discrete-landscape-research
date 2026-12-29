"""Select pilot rates and classify E548 using matched validation curves."""

import argparse
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def collect(results_dir, stage, gpu):
    results = {}
    for path in sorted(results_dir.glob("*/done.json")):
        config = json.loads((path.parent / "config.json").read_text())
        if config["stage"] != stage or config["environment"].get("gpu") != gpu:
            continue
        identity = config["training_identity"]
        key = (identity["method"], identity["seed"], identity["rate"])
        if key in results:
            raise ValueError(f"More than one completed run for {key}")
        done = json.loads(path.read_text())
        if done["test_used"] or not math.isfinite(done["curve"][-1]["nll"]):
            raise ValueError(f"Invalid validation curve for {key}")
        results[key] = {"metadata": config, "metrics": done}
    return results


def ensure_matched(rows):
    signatures = set()
    for row in rows:
        identity = row["metadata"]["training_identity"]
        common = {key: value for key, value in identity.items() if key not in ("method", "rate")}
        positions = [(p["step"], p["tokens"], p["evaluation_tokens"]) for p in row["metrics"]["curve"]]
        signatures.add(json.dumps([common, positions], sort_keys=True))
    if len(signatures) != 1:
        raise ValueError("Dataset, GPU, training identity, or evaluation positions differ within a seed")


def classify(gap, earlier_gap, relative, cfg):
    if not relative:
        return "limited-investigation"
    if gap <= math.log(cfg["support_ppl_ratio"]):
        return "support"
    if gap <= math.log(cfg["continue_ppl_ratio"]) and gap < earlier_gap:
        return "provisional"
    return "limited-investigation"


def pilot(config, results):
    seed = config["seeds"]["pilot"]
    keys = [(method, seed, rate) for method, rates in config["methods"].items() for rate in rates]
    ensure_matched([results[key] for key in keys])
    selected, rows = {}, {}
    for method, rates in config["methods"].items():
        rows[method] = [{"rate": rate, "nll": results[method, seed, rate]["metrics"]["curve"][-1]["nll"],
                         "run_id": results[method, seed, rate]["metrics"]["run_id"]} for rate in rates]
        selected[method] = min(rows[method], key=lambda row: (row["nll"], row["rate"]))["rate"]
    return {"selected_rates": selected, "pilot": rows}


def main_summary(config, results):
    rates = config["selected_rates"]
    gate = config["gate"]
    rows = {}
    for seed in config["seeds"]["main"]:
        runs = {method: results[method, seed, rate] for method, rate in rates.items()}
        ensure_matched(runs.values())
        curves = {method: row["metrics"]["curve"] for method, row in runs.items()}
        earlier = next(i for i, row in enumerate(curves["R0"]) if row["tokens"] >= gate["trend_tokens"][0])
        seed_rows = {}
        for method, curve in curves.items():
            nll = curve[-1]["nll"]
            earlier_gap = curve[earlier]["nll"] - curves["R0"][earlier]["nll"]
            gap = nll - curves["R0"][-1]["nll"]
            stable = nll < curve[earlier]["nll"] < curve[0]["nll"]
            seed_rows[method] = {
                "run_id": runs[method]["metrics"]["run_id"], "nll": nll, "ppl": curve[-1]["ppl"],
                "gap_nll_8m": earlier_gap, "ppl_ratio_to_r0": math.exp(gap), "stable_observed_improvement": stable,
                "gate": classify(gap, earlier_gap, stable, gate),
                "ppl_ratio_to_counter": math.exp(nll - curves["D-counter"][-1]["nll"]),
            }
        rows[str(seed)] = seed_rows
    candidates = [method for method in ("D-counter", "sign-group") if all(
        seed_rows[method]["gate"] != "limited-investigation" for seed_rows in rows.values())]
    return {"seeds": rows, "counter_family_candidates": candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--stage", choices=("pilot", "main"), required=True)
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/experiments/E548.json").read_text())
    results = collect(args.results, args.stage, args.gpu)
    summary = (pilot if args.stage == "pilot" else main_summary)(config, results)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
