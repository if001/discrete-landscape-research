import argparse
import io
import json
import platform
import resource
import subprocess
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.coarsen import coarse_episode
from landscape.panels import ReferencePanels, sha256, write_json
from landscape.search import budgeted_oracle


def extend_grids(reference, old, panels):
    result = {}
    for seed in sorted({p["seed"] for p in panels.values()}):
        reference.load(seed, reference.config["step"])
        for key, panel in panels.items():
            if panel["seed"] != seed:
                continue
            axes = [(name, tuple(index)) for name, index in panel["axes"]]
            anchor = reference.anchor(axes)
            if list(anchor) != panel["anchors"]:
                raise RuntimeError("E401 panel's reference anchor differs")
            original_axes = panel["states"]
            original = dict(zip(product(*original_axes), old[key].ravel(), strict=True))
            choices = [tuple(sorted(set(axis) | {0})) for axis in original_axes]
            positions = list(product(*choices))
            vals = [float(original[p]) if p in original else reference.loss(panel["dataset"], axes, p)
                    for p in positions]
            result[key] = choices, positions, np.asarray(vals)
        reference.assert_restored()
    return result


def summarize(records, panels, grids, budgets):
    rows = defaultdict(list)
    verification = set()
    for key, method, trace in records:
        states, _, truth = grids[key]
        best = float(truth.min())
        width = float(np.ptp(truth))
        for budget in budgets:
            actual = min(budget, len(trace["loss"]))
            i = int(np.argmin(trace["loss"][:actual]))
            selected = tuple(trace["points"][i])
            verification.add((key, selected))
            regret = float(trace["loss"][i] - best)
            row = {
                "regret": regret, "normalized_regret": regret / width if width else 0.0,
                "actual_evaluations": actual,
                "candidate_seconds": sum(trace["candidate_seconds"][:actual]),
                "retained_candidates": trace["candidate_keys"],
            }
            if method in ("fixed", "zero"):
                anchor = panels[key]["anchors"]
                inactive = set(range(len(anchor))) - set(trace["retained"])
                target = anchor if method == "fixed" else [0] * len(anchor)
                eligible = [j for j, point in enumerate(trace["points"][:actual])
                            if all(point[axis] == target[axis] for axis in inactive)]
                j = min(eligible, key=trace["loss"].__getitem__)
                verification.add((key, tuple(trace["points"][j])))
                feasible_regret = trace["loss"][j] - best
                row["feasible_normalized_regret"] = feasible_regret / width if width else 0.0
            rows[method, budget].append(row)
    methods = sorted({m for m, _ in rows})
    summary = {
        method: {budget: {
            **{metric: float(np.mean([row[metric] for row in rows[method, budget]]))
               for metric in ("regret", "normalized_regret", "actual_evaluations", "candidate_seconds", "retained_candidates")},
            "exact_minimum_fraction": float(np.mean([row["regret"] == 0 for row in rows[method, budget]])),
            **({"feasible_normalized_regret": float(np.mean(
                [row["feasible_normalized_regret"] for row in rows[method, budget]]
            ))} if method in ("fixed", "zero") else {}),
        } for budget in budgets} for method in methods
    }
    return summary, verification


def verify(reference, grids, panels, queries, atol):
    before = reference.forward_calls
    current = None
    points_by_panel = {key: dict(zip(points, values, strict=True)) for key, (_, points, values) in grids.items()}
    rows = []
    for key, point in sorted(queries, key=lambda item: (panels[item[0]]["seed"], item)):
        panel = panels[key]
        if panel["seed"] != current:
            reference.load(panel["seed"], reference.config["step"])
            current = panel["seed"]
        axes = [(name, tuple(index)) for name, index in panel["axes"]]
        actual = reference.loss(panel["dataset"], axes, point)
        expected = float(points_by_panel[key][point])
        if abs(actual - expected) > atol:
            raise RuntimeError(f"Forward check failed: {key}, {point}")
        rows.append({"panel": key, "codes": point, "stored_loss": expected, "forward_loss": actual})
    reference.assert_restored()
    return {"cases": len(rows), "forward_calls": reference.forward_calls - before,
            "maximum_absolute_difference": max(abs(r["stored_loss"] - r["forward_loss"]) for r in rows),
            "records": rows}


def run(config, args, old, panels, output):
    reference = ReferencePanels(ROOT, config, args.checkpoint_archive, args.seed0_checkpoints)
    grids = extend_grids(reference, old, panels)
    counts = {"new_grid_forward_calls": reference.forward_calls, "new_grid_tokens": reference.tokens}
    np.savez_compressed(output / "extended-surfaces.npz", **{
        key: vals.reshape(tuple(map(len, states))) for key, (states, _, vals) in grids.items()
    })
    write_json(output / "extended-setup.json", {
        key: {"states": states, "anchors": panels[key]["anchors"], "original_grid_states": panels[key]["states"]}
        for key, (states, _, _) in grids.items()
    })
    traces = []
    cap = max(config["budgets"])
    with (output / "traces.jsonl").open("x", buffering=1) as stream:
        for key, (states, points, truth) in grids.items():
            mapping = {point: i for i, point in enumerate(points)}
            for method in config["methods"]:
                oracle = budgeted_oracle(truth, cap)
                trace = coarse_episode(states, tuple(panels[key]["anchors"]), cap,
                                       lambda point: oracle(mapping[point]), method, config["retain_axes"],
                                       config["rbf_length_codes"], config["rbf_ridge"])
                stream.write(json.dumps({"panel": key, "method": method, **trace}, allow_nan=False) + "\n")
                traces.append((key, method, trace))
    best, queries = summarize(traces, panels, grids, config["budgets"])
    checked = verify(reference, grids, panels, queries, config["live_atol"])
    write_json(output / "live-verification.json", checked)
    paired = {}
    primary = config["primary_budget"]
    for method in config["methods"]:
        if method == "full":
            continue
        hits = []
        for key in panels:
            left = next(trace for k, m, trace in traces if (k, m) == (key, "full"))
            right = next(trace for k, m, trace in traces if (k, m) == (key, method))
            hits.append(np.sign(min(left["loss"][:primary]) - min(right["loss"][:primary])))
        paired[method] = {"reduced_better": int(np.sum(np.asarray(hits) > 0)), "equal": int(np.sum(np.asarray(hits) == 0)),
                          "full_better": int(np.sum(np.asarray(hits) < 0))}
    return {
        **counts, "grids": len(grids), "expanded_grid_state_counts": sorted({len(p) for _, p, _ in grids.values()}),
        "lookup_evaluations": sum(len(trace["loss"]) for _, _, trace in traces),
        "methods_by_budget": best, "paired_primary": paired, "primary_budget": primary,
        "verified": {k: v for k, v in checked.items() if k != "records"},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surfaces", type=Path, required=True)
    parser.add_argument("--panel-setup", type=Path, required=True)
    parser.add_argument("--checkpoint-archive", type=Path, required=True)
    parser.add_argument("--seed0-checkpoints", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw = (ROOT / "configs/experiments/E404.json").read_bytes()
    own = json.loads(raw)
    base_raw = (ROOT / own["base_panels"]).read_bytes()
    config = json.loads(base_raw) | own
    grids_raw, setup_raw = args.surfaces.read_bytes(), args.panel_setup.read_bytes()
    if sha256(grids_raw) != config["surface_sha256"] or sha256(setup_raw) != config["panel_setup_sha256"]:
        parser.error("E401 source SHA-256 mismatch")
    panels = json.loads(setup_raw)["panels"]
    with np.load(io.BytesIO(grids_raw)) as data:
        old = {key: data[key] for key in data.files}
    if len(panels) != 24 or set(old) != set(panels):
        raise ValueError("Expected the complete E401 panel set")
    if args.smoke:
        key = "s1_qk_l0_d1"
        panels = {key: panels[key]}
        config.update(budgets=[16], primary_budget=16)
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed0_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E404" / run_id
    output.mkdir(parents=True)
    meta = {"run_id": run_id, "status": "running", "smoke": args.smoke, "started_at": now.isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "config_sha256": sha256(raw), "base_panels_sha256": sha256(base_raw),
            "source_surface_sha256": sha256(grids_raw), "source_panel_sha256": sha256(setup_raw),
            "checkpoint_archive_sha256": config["checkpoint_archive_sha256"],
            "device": "cpu", "numpy": np.__version__, "python": platform.python_version(), "platform": platform.platform()}
    write_json(output / "metadata.json", meta)
    start = perf_counter()
    try:
        summary = run(config, args, old, panels, output)
        write_json(output / "summary.json", {**summary, "elapsed_seconds": perf_counter() - start,
                                           "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        meta["status"] = "completed"
    except BaseException as error:
        meta.update(status="failed", error=repr(error))
        raise
    finally:
        meta["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "metadata.json", meta)
    print(output.resolve())


if __name__ == "__main__":
    main()
