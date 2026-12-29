"""Run one E548 arm using the versioned Phase 12 configuration."""

import argparse
import json
from pathlib import Path

from lowbit_learning.lm.runner import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--stage", choices=("smoke", "pilot", "main", "diagnosis"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    config = json.loads((root / "configs/experiments/E548.json").read_text())
    if args.stage == "diagnosis":
        actual = {name: getattr(args, name) for name in ("method", "seed", "rate")}
        if actual != config["diagnosis"]:
            parser.error("Use the fixed E548 diagnosis method, seed and rate")
    execute(config, "E548", **vars(args))


if __name__ == "__main__":
    main()
