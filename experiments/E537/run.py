import importlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import main
from lowbit_learning.quantization import Codes


BASE_MODULES = {"C-block": "E536", "B-identity": "E535", "B-lowrank": "E535", "E-local": "E538"}


class CounterCodes(Codes):
    def apply(self, gradients, rate, *, prefix="", mode="sr", threshold=4):
        super().apply(gradients, rate, prefix=prefix, mode="counter", threshold=threshold)


def comparison(config, seed, rate, method):
    base = method.removesuffix("-counter")
    module = importlib.import_module(f"experiments.{BASE_MODULES[base]}.run")
    model = module.METHODS[base](config, seed, rate, base)
    if method.endswith("-counter"):
        model.codes.__class__ = CounterCodes
    return model


METHODS = {name: comparison for base in BASE_MODULES for name in (base, base + "-counter")}

if __name__ == "__main__":
    main("E537", METHODS)
