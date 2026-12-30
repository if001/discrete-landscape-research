"""Compare matched validation points and aggregate actual clamped movement."""

import argparse
import math
from pathlib import Path

import torch

from experiments.E551.run import read
from experiments.E562.train import ROOT
from lowbit_learning.lm.runner import write_json


def snapshot(path, entry, point, width, include_grid):
    observations = read(path / "diagnostics.json") if (path / "diagnostics.json").exists() else []
    sample = next((row["per_tensor"] for row in observations if row["step"] == point["step"]), {})
    scales = entry["scales"]
    groups = {}
    for name, values in sample.items():
        scale = scales[name]
        group_name = "matrices" if name.endswith("weight") and values["elements"] > 8192 else "vectors"
        group = groups.setdefault(group_name, dict(elements=0, moved=0, pulses=0, code_distance=0,
            cumulative_l1=0., cumulative_squared=0., evidence=0, cancelled=0, boundary_discard=0,
            pulse_clamps=0, residue_switches=0, clipping_elements=0., saturated_elements=0.,
            sampled_net_l1_estimate=0.))
        n = values["elements"]
        group["elements"] += n
        group["moved"] += values["moved_count"]
        group["pulses"] += values["threshold_count"]
        group["code_distance"] += values.get("code_distance", values["moved_count"])
        group["cumulative_l1"] += scale * values.get("cumulative_code_distance", values["cumulative_moved_count"])
        group["cumulative_squared"] += scale**2 * values.get("cumulative_squared_code_distance",
                                                             values["cumulative_moved_count"])
        group["sampled_net_l1_estimate"] += n * scale * values["sample_mean_absolute_net_code_change"]
        group["evidence"] += values["evidence_count"]
        group["cancelled"] += values["cancelled_count"]
        group["boundary_discard"] += values["boundary_discard_count"]
        group["pulse_clamps"] += values.get("pulse_clamp_count", 0)
        group["residue_switches"] += values.get("residue_switch_count", 0)
        group["clipping_elements"] += n * values["probability_clip_fraction"]
        group["saturated_elements"] += n * values["at_bounds_fraction"]
    for group in groups.values():
        n = group["elements"]
        group["cumulative_real_rms"] = math.sqrt(group["cumulative_squared"] / n)
        group["change_fraction"] = group["moved"] / n
        group["pulse_fraction"] = group["pulses"] / n
        group["clip_fraction"] = group["clipping_elements"] / n
        group["saturation_fraction"] = group["saturated_elements"] / n
        group["cancellation_fraction"] = group["cancelled"] / max(1, group["evidence"])
    result = {"groups": groups, "per_tensor": sample}
    if not include_grid:
        return result
    checkpoint = torch.load(path / f'checkpoint-{point["step"]:07d}.pt', map_location="cpu", weights_only=True)
    grid = {}
    for name, code in checkpoint["learner"]["codes"].items():
        if code.ndim != 2:
            continue
        histogram = torch.bincount((code.to(torch.int16) + 128).flatten().long(), minlength=241)
        residues = torch.bincount(torch.arange(-128, 113) % 16, weights=histogram.double(), minlength=16)
        grid[name] = {"code_counts_from_minus128": histogram.tolist(),
                      "code_residues_mod_16": residues.int().tolist(),
                      "distinct_codes": int(histogram.count_nonzero()), "pulse_width": width}
    result["grid"] = grid
    return result


def collect(runs, *, detailed=False):
    plan = read(ROOT / "configs/experiments/E562.json")
    gate = plan["gate"]
    paths = {name: runs / folder for name, folder in plan["reference"].items()}
    for path in sorted((runs / "E562").glob("*/done.json")):
        config = read(path.parent / "config.json")
        if config["stage"] == "main" and config["config"]["phase15"] == plan:
            paths[config["config"]["phase15_arm"]] = path.parent
    rows = {}
    positions = None
    matched_model = None
    fine_initialization = None
    for arm, path in paths.items():
        entry, done = (read(path / f"{key}.json") for key in ("config", "done"))
        identity = entry["training_identity"]
        if (identity["seed"], identity["dataset_sha256"], identity["batch"], identity["microbatch"]) != (
                plan["seed"], plan["dataset_sha256"], 12, 4):
            raise ValueError(f"Training identity differs for {arm}")
        if matched_model is None:
            matched_model = identity["model"], identity["warmup"]
        if (identity["model"], identity["warmup"]) != matched_model:
            raise ValueError(f"Model or warmup length differs for {arm}")
        if identity.get("matrix_grid") == [-128, 112]:
            initial = (entry["initial_quantization"], entry["scales"], entry["centers"],
                       done["curve"][0]["nll"])
            if fine_initialization is None:
                fine_initialization = initial
            if initial[:3] != fine_initialization[:3] or abs(initial[3] - fine_initialization[3]) > 1e-5:
                raise ValueError(f"Fine-grid initialization differs for {arm}")
        curve = [point for point in done["curve"] if point["tokens"] < plan["main_tokens"] + 6144]
        matched = [(point["step"], point["tokens"], point["evaluation_tokens"]) for point in curve]
        if positions is None:
            positions = matched
        if matched != positions:
            raise ValueError(f"Evaluation positions differ for {arm}")
        item = {"run": str(path), "commit": entry["commit"], "identity": identity, "curve": curve,
                "matrix_initial_error": entry["update_rule"].get("initial_matrix_error")}
        if detailed:
            item.update(progress=read(path / "progress.json"), done=done)
            item["diagnostics"] = {
                str(mark): snapshot(path, entry, next(p for p in curve if mark <= p["tokens"] < mark + 6144),
                                    plan["arms"].get(arm, {}).get("width", 1), arm in plan["arms"])
                for mark in (gate["earlier_tokens"], gate["primary_tokens"])}
        rows[arm] = item
    for required in ("D8-wide", "D8-small"):
        if required not in rows:
            raise ValueError(f"No completed main run for {required}")

    def quality(arm, target):
        return next(p for p in rows[arm]["curve"] if target <= p["tokens"] < target + 6144)

    final, previous = gate["primary_tokens"], gate["earlier_tokens"]
    decisions = {}
    for arm in plan["arms"]:
        if arm not in rows:
            continue
        current = quality(arm, final)
        improvement = 1 - current["ppl"] / quality("D8-old", final)["ppl"]
        ratio = current["ppl"] / quality("D4-ref", final)["ppl"]
        gaps = [quality(arm, t)["nll"] - quality("D4-ref", t)["nll"] for t in (previous, final)]
        passed = improvement >= gate["old_ppl_minimum_improvement"] and (
            ratio <= gate["int4_ppl_maximum_ratio"] or gaps[1] < gaps[0])
        decisions[arm] = {"old_ppl_improvement": improvement, "int4_ppl_ratio": ratio,
                          "nll_gaps": gaps, "passes": passed, "final_nll": current["nll"]}
    eligible = [arm for arm, row in decisions.items() if row["passes"] and arm != "D8-small"]
    chosen = min(eligible, key=lambda name: decisions[name]["final_nll"], default=None)
    wide = decisions["D8-wide"]
    allow_mid = (not wide["passes"] and wide["old_ppl_improvement"] >= gate["old_ppl_minimum_improvement"]
                 and wide["int4_ppl_ratio"] <= gate["optional_mid_maximum_int4_ppl_ratio"])
    return {"rows": rows, "gate": decisions, "selected": chosen, "allow_mid": allow_mid}


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact-output", type=Path)
    args = parser.parse_args()
    results = collect(args.drive / "runs", detailed=True)
    write_json(args.output, results)
    if args.compact_output:
        for row in results["rows"].values():
            for point in row["diagnostics"].values():
                point.pop("per_tensor")
                point.pop("grid", None)
            row["timing"] = {key: row["progress"].get(key) for key in
                             ("training_seconds", "evaluation_seconds", "checkpoint_seconds",
                              "training_memory_peaks")}
            row["artifacts"] = {key: row["done"].get(key) for key in
                                ("capacity", "diagnostic_state_bytes", "checkpoint_bytes",
                                 "fp32_workspace_tensor_sizes", "final_checkpoint", "test_used")}
            del row["progress"], row["done"]
        write_json(args.compact_output, results)


if __name__ == "__main__":
    main()
