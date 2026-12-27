"""Hold the real quantization range fixed while varying precision and update rule."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.run import parser, run
from experiments.E540.run import bounds
from experiments.E542.run import settings
from experiments.E544.run import PackedStudy


def precision_config(cfg, bits):
    scale = cfg["counter_study"]
    return cfg | {"learning": cfg["learning"] | {"int4_bounds": bounds(bits)},
                  "calibration_bounds": bounds(scale.get("calibration_bits", 4))}


if __name__ == "__main__":
    cfg = settings("E545")
    study = cfg["counter_study"]
    cli = parser("E545")
    cli.set_defaults(interval=study["validation_interval"])
    args = cli.parse_args()
    options = study["methods"][args.method]
    run(args, dict.fromkeys(study["methods"], PackedStudy), precision_config(cfg, options["bits"]))
