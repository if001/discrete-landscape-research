"""Train the locked independent conditions on their common data stream."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.run import parser, run
from experiments.E542.run import settings
from experiments.E544.run import PackedStudy
from experiments.E545.run import precision_config


def configuration(method):
    cfg = settings("E546")
    bits = cfg["counter_study"]["methods"].get(method, {}).get("bits", 4)
    return precision_config(cfg, bits)


if __name__ == "__main__":
    cli = parser("E546")
    seed_config = settings("E546")["counter_study"]
    cli.set_defaults(interval=seed_config["validation_interval"], best_validation=True)
    args = cli.parse_args()
    run(args, dict.fromkeys(seed_config["methods"], PackedStudy), configuration(args.method))
