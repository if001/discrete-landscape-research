"""Export the verified E564 curves, auxiliary evaluation and D3/D4 results."""

import argparse
from pathlib import Path

from experiments.E551.run import read
from lowbit_learning.lm.runner import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", type=Path, required=True)
    parser.add_argument("--artificial", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.confirmation
    done = read(root / "done.json")
    if not done["auxiliary"]:
        raise ValueError("The frozen auxiliary evaluation is incomplete")
    comparison = read(root / "comparison.json")
    for seed, arms in comparison["rows"].items():
        for arm, row in arms.items():
            supplemental = read(root / f"{arm}-{seed}.json")
            run = row["done"]
            if supplemental["checkpoint"] != run["final_checkpoint"] or not Path(run["final_checkpoint"]).is_file():
                raise ValueError(f"{arm}/{seed} is missing the matching checkpoint")
            row["timing"] = {key: row["progress"].get(key) for key in
                             ("training_seconds", "evaluation_seconds", "checkpoint_seconds",
                              "training_memory_peaks")}
            row["artifacts"] = {key: run.get(key) for key in
                                ("capacity", "diagnostic_state_bytes", "checkpoint_bytes", "final_checkpoint",
                                 "test_used", "fp32_workspace_tensor_sizes")}
            row["commit"] = row["metadata"]["commit"]
            row["resume"] = row["metadata"].get("resume")
            row["identity"] = row["metadata"]["training_identity"]
            row["supplemental"] = supplemental["metrics"]
            del row["done"], row["progress"], row["metadata"]
    comparison["confirmation_run_id"] = root.name
    comparison["auxiliary"] = read(root / "auxiliary-metadata.json")
    artificial = read(args.artificial)
    if {(row["task"], row["seed"]) for row in artificial} != {
            (task, seed) for task in ("D3", "D4") for seed in (13, 14, 15)}:
        raise ValueError("The paired artificial regressions are incomplete")
    comparison["artificial"] = artificial
    write_json(args.output, comparison)


if __name__ == "__main__":
    main()
