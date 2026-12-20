import argparse
import json
import platform
import resource
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.block_search import block_episode
from landscape.panels import ReferencePanels, sha256, three_codes, write_json


def context_probe(reference, dataset, axes, states, anchors, after):
    base, changed = [], []
    for a, b in product(*states[:2]):
        panel = (a, b) + anchors[2:4]
        base.append(reference.loss(dataset, axes, panel + anchors[4:]))
        changed.append(reference.loss(dataset, axes, panel + after[4:]))
    left, right = np.asarray(base), np.asarray(changed)
    shape_delta = np.sqrt(np.mean(((left - left.mean()) - (right - right.mean())) ** 2))
    scale = max(float(left.std()), float(right.std()))
    return {"changed_context_axes": sum(a != b for a, b in zip(anchors[4:], after[4:], strict=True)),
            "original_loss": base, "changed_loss": changed,
            "centered_nrmse": float(shape_delta / scale) if scale else None,
            "best_state_changed": bool(left.argmin() != right.argmin())}


def execute(config, reference, output):
    blocks = {
        "single": [(i,) for i in range(8)],
        "aligned": [(0, 1, 2, 3), (4, 5, 6, 7)],
        "mixed": [(0, 1, 4, 5), (2, 3, 6, 7)],
    }
    blocks["hybrid"] = blocks["single"] + blocks["aligned"]
    rows, probes = [], []
    audit_count = 0
    max_difference = 0.0
    search_forward_calls = 0
    search_tokens = 0
    with (output / "traces.jsonl").open("x", buffering=1) as stream:
        for seed in config["seeds"]:
            reference.load(seed, config["step"])
            for family, dataset, ep in product(config["families"], config["datasets"], config["episode_seeds"]):
                raw_axes = config["groups"][f"{family}_l0"] + config["groups"][f"{family}_l1"]
                axes = [(name, tuple(index)) for name, index in raw_axes]
                anchors = reference.anchor(axes)
                states = [three_codes(code, config["codes"]) for code in anchors]
                rng = np.random.default_rng(ep)
                anchor_idx = np.ravel_multi_index(tuple(axis.index(code) for axis, code in zip(states, anchors, strict=True)), (3,)*8)
                # Draw shared initial points without replacing the existing anchor.
                initial_ids = rng.choice(3**8-1, config["initial_count"]-1, replace=False)
                initial_ids[initial_ids >= anchor_idx] += 1
                initial = [anchors] + [
                    tuple(states[i][index] for i, index in enumerate(np.unravel_index(value, (3,)*8)))
                    for value in initial_ids
                ]
                for method in config["methods"]:
                    count, tokens = reference.forward_calls, reference.tokens
                    history = block_episode(states, initial, config["budget"],
                                            lambda codes: reference.loss(dataset, axes, codes),
                                            blocks[method], config["rbf_length_codes"], config["rbf_ridge"],
                                            np.random.default_rng(ep + 100000))
                    search_forward_calls += reference.forward_calls - count
                    search_tokens += reference.tokens - tokens
                    best = int(np.argmin(history["loss"]))
                    chosen = history["points"][best]
                    repeated = reference.loss(dataset, axes, chosen)
                    difference = abs(repeated - history["loss"][best])
                    if difference > config["live_atol"]:
                        raise RuntimeError(f"Re-evaluated best state differs: {seed} {family} {method}")
                    audit_count += 1
                    max_difference = max(max_difference, difference)
                    row = {"seed": seed, "family": family, "dataset": dataset, "episode_seed": ep,
                           "method": method, "anchors": anchors, "states": states,
                           "axes": axes, "final_recheck_loss": repeated, **history}
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    rows.append(row)
                    if method == "hybrid" and ep == config["episode_seeds"][0]:
                        probe = context_probe(reference, dataset, axes, states, anchors, chosen)
                        probes.append({"seed": seed, "family": family, "dataset": dataset, **probe})
            reference.assert_restored()
    write_json(output / "context-probes.json", probes)
    results = {}
    for method in config["methods"]:
        selected = [row for row in rows if row["method"] == method]
        results[method] = {}
        for budget in config["report_budgets"]:
            improvement = [
                min(row["loss"][:config["initial_count"]]) - min(row["loss"][:budget]) for row in selected
            ]
            results[method][budget] = {
                "episodes": len(selected), "mean_improvement": float(np.mean(improvement)),
                "median_improvement": float(np.median(improvement)),
                "fraction_improved": float(np.mean(np.asarray(improvement) > 0)),
                "mean_candidate_seconds": float(np.mean([sum(row["candidate_seconds"][:budget]) for row in selected])),
                "mean_axes_changed": float(np.mean([np.mean(row["axes_changed"][config["initial_count"]:budget]) for row in selected])),
                "restarts": sum(sum(row["restarts"][:budget]) for row in selected),
            }
    paired = {}
    for method in config["methods"]:
        if method == "single":
            continue
        comparisons = []
        for group in range(0, len(rows), len(config["methods"])):
            base = next(row for row in rows[group:group + len(config["methods"])] if row["method"] == "single")
            other = next(row for row in rows[group:group + len(config["methods"])] if row["method"] == method)
            k = config["primary_budget"]
            comparisons.append(np.sign(min(base["loss"][:k]) - min(other["loss"][:k])))
        paired[method] = {"group_better": int(np.sum(np.asarray(comparisons) > 0)),
                          "same": int(np.sum(np.asarray(comparisons) == 0)),
                          "single_better": int(np.sum(np.asarray(comparisons) < 0))}
    return {
        "results": results, "paired_primary": paired, "traces": len(rows),
        "live_search_forward_calls": search_forward_calls, "live_search_tokens": search_tokens,
        "audit_and_probe_forward_calls": reference.forward_calls - search_forward_calls,
        "audit_count": audit_count, "max_final_recheck_difference": max_difference,
        "probes": len(probes), "changed_context_probes": sum(row["changed_context_axes"] > 0 for row in probes),
        "probe_median_changed_context_nrmse": float(np.median(
            [row["centered_nrmse"] for row in probes if row["changed_context_axes"] > 0]
        )) if any(row["changed_context_axes"] > 0 for row in probes) else None,
        "probe_best_changed_count": sum(row["best_state_changed"] for row in probes),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-archive", type=Path, required=True)
    parser.add_argument("--seed0-checkpoints", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw = (ROOT / "configs/experiments/E403.json").read_bytes()
    config = json.loads(raw)
    base_raw = (ROOT / config["base_panels"]).read_bytes()
    config = json.loads(base_raw) | config
    if args.smoke:
        config.update(seeds=[1], families=["qk"], datasets=["d1"], episode_seeds=[40321],
                      budget=8, primary_budget=8, report_budgets=[8])
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['episode_seeds'][0]}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E403" / run_id
    output.mkdir(parents=True)
    meta = {"run_id": run_id, "status": "running", "smoke": args.smoke, "started_at": now.isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "config_sha256": sha256(raw), "base_panels_sha256": sha256(base_raw),
            "checkpoint_archive_sha256": config["checkpoint_archive_sha256"],
            "device": "cpu", "numpy": np.__version__, "python": platform.python_version(), "platform": platform.platform()}
    write_json(output / "metadata.json", meta)
    start = perf_counter()
    try:
        reference = ReferencePanels(ROOT, config, args.checkpoint_archive, args.seed0_checkpoints)
        results = execute(config, reference, output)
        write_json(output / "summary.json", {**results, "elapsed_seconds": perf_counter() - start,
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
