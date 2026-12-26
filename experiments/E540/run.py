"""Run a fixed shape-and-bit condition with common real quantization endpoints."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import ROOT, config, parser, run


def plan():
    return json.loads((ROOT / "configs/experiments/E540.json").read_text())


def bounds(bits):
    return [-(2**(bits - 1)), 2**(bits - 1) - 1]


def settings(size, bits):
    cfg = config()
    study = plan()
    cfg["ref"]["model"].update(study["model_sizes"][size])
    cfg["calibration_bounds"] = bounds(study["calibration_bits"])
    cfg["learning"]["int4_bounds"] = bounds(bits)
    cfg["scale_study"] = study
    return cfg


if __name__ == "__main__":
    p = parser("E540")
    p.add_argument("--size", choices=tuple(plan()["model_sizes"]), required=True)
    p.add_argument("--bits", type=int, choices=plan()["bits"], required=True)
    args = p.parse_args()
    run(args, None, settings(args.size, args.bits))
