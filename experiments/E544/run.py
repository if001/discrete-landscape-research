"""Evaluate signal information and temporal accumulation at fixed budgets."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.E533.run import parser, run
from experiments.E542.run import settings
from lowbit_learning.counter_codec import pack_residual, residual_bits, unpack_residual
from lowbit_learning.signals import SignalStudy


class PackedStudy(SignalStudy):
    def state_dict(self):
        state = super().state_dict()
        if self.setting["rule"] == "counter":
            state["packed_counters"] = {
                key: pack_residual(value, self.threshold) for key, value in state.pop("counters").items()
            }
        return state

    def load_state_dict(self, state):
        if "packed_counters" in state:
            state = dict(state)
            state["counters"] = {key: unpack_residual(data, self.codes.layout[key], self.threshold)
                                 for key, data in state.pop("packed_counters").items()}
        super().load_state_dict(state)

    def memory(self):
        measured = super().memory()
        if self.setting["rule"] == "counter":
            width = residual_bits(self.threshold)
            measured["counter"]["logical_bits"] = width * sum(c.numel() for c in self.codes.counters.values())
        return measured


if __name__ == "__main__":
    cfg = settings("E544")
    study = cfg["counter_study"]
    cli = parser("E544")
    cli.set_defaults(interval=study["validation_interval"])
    run(cli.parse_args(), dict.fromkeys(study["methods"], PackedStudy), cfg)
