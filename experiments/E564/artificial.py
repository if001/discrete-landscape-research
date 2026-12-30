"""Run the selected natural-language update rule on existing D3/D4 regressions."""

import argparse
from pathlib import Path

import torch

from experiments.E533.run import parser, run
from experiments.E542.run import settings
from experiments.E545.run import precision_config
from experiments.E553.run import AdaptiveCounter
from experiments.E556.run import fixed_pair_probe
from experiments.E551.run import read
from experiments.E564.train import ROOT, load_plan
from lowbit_learning.interfaces import initial_model
from lowbit_learning.quantization import Codes
from lowbit_learning.state_transition import convert_counter_width, transition
from lowbit_learning.strength import rms_displacement


class ConfirmedCounter(AdaptiveCounter):
    def __init__(self, config, seed, rate, method):
        self.rate, self.seed, self.method = rate, seed, method
        self.setting = config["counter_study"]["methods"][method]
        self.threshold = self.setting["threshold"]
        model, scales, centers = initial_model(config, seed)
        self.pulse = config["phase15_artificial"]["matrix_pulse"]
        self.switch = config["phase15_artificial"]["matrix_width_switch"]
        self.switch_step = config["phase15_artificial"]["train_steps"] // 2
        self.completed = 0
        self.matrix_width = self.pulse["width"]
        bounds = config["learning"]["int4_bounds"]
        fine_bounds = {}
        for name, tensor in model.named_parameters():
            if tensor.ndim == 2:
                scales[name] /= 16
                fine_bounds[name] = (bounds[0] * 16, bounds[1] * 16)
        self.codes = Codes(model, scales, centers, bounds, seed + 100533, tensor_bounds=fine_bounds)

    def state_dict(self):
        return super().state_dict() | {"completed": self.completed, "matrix_width": self.matrix_width}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        self.completed = state["completed"]
        self.matrix_width = state["matrix_width"]

    @torch.no_grad()
    def update(self, gradients):
        if self.switch and self.completed == self.switch_step:
            new_width = self.switch["new_width"]
            for name, bounds in self.codes.tensor_bounds.items():
                code, counter = self.codes.q[name], self.codes.counters[name]
                if self.switch.get("reset_counter"):
                    counter.zero_()
                else:
                    code, counter, _, _ = convert_counter_width(code, counter, bounds, self.matrix_width, new_width)
                    self.codes.q[name], self.codes.counters[name] = code, counter
            self.matrix_width = new_width
        width = self.matrix_width
        strength = self.switch["new_strength"] if self.switch and self.completed >= self.switch_step else self.rate
        moved = 0
        for name, gradient in gradients.items():
            q = self.codes.q[name]
            if name not in self.codes.counters:
                self.codes.counters[name] = torch.zeros_like(q)
            counter = self.codes.counters[name]
            scale = self.codes.scales[name]
            if name in self.codes.tensor_bounds:
                current_width, bounds = width, self.codes.tensor_bounds[name]
                signal, _ = rms_displacement(gradient, scale * self.pulse["signal_scale_multiplier"],
                                             strength, self.pulse["epsilon"])
            else:
                current_width, bounds = 1, self.codes.bounds
                signal, _ = rms_displacement(gradient, scale, self.rate, self.setting["minimum_code_rms"])
            after = transition(q, signal, self.codes.rng, bounds, "counter", counter, self.threshold, width=current_width)
            moved += int((after != q).count_nonzero())
            self.codes.q[name] = after
        self.completed += 1
        return {"changed": moved}

    def memory(self):
        measured = super().memory()
        measured["codes"]["logical_bits"] += 4 * sum(self.codes.q[name].numel() for name in self.codes.tensor_bounds)
        return measured


def main():
    cli = argparse.ArgumentParser(description=__doc__, add_help=False)
    cli.add_argument("--drive", type=Path, required=True)
    launch, synthetic = cli.parse_known_args()
    args = parser("E564").parse_args(synthetic)
    runs = launch.drive / "runs"
    plan, metadata, chosen = load_plan(runs)
    seed = str(plan["seeds"][0])
    reference = read(runs / plan["references"][seed]["int4"] / "done.json")
    point = chosen["done"]["curve"][-1]
    comparator = reference["curve"][-1]
    if point["tokens"] != comparator["tokens"] or point["nll"] >= comparator["nll"]:
        raise ValueError("Artificial regressions require a natural-language improvement at the matched budget")
    if args.rate != metadata["training_identity"]["rate"]:
        raise ValueError("Keep the selected starting strength")
    if args.output_root != runs:
        raise ValueError("Keep regression artifacts in the experiment Drive directory")
    pair_setup = read(ROOT / "configs/experiments/E556.json")
    if args.seed not in pair_setup["seeds"] or args.task not in pair_setup["tasks"]:
        raise ValueError("Reuse the E556 D3/D4 tasks and seeds")
    if args.steps not in (8, pair_setup["train_steps"]):
        raise ValueError("Use the E556 2,048-update budget for the regression")
    cfg = precision_config(settings("E553"), 4)
    training = metadata["config"]["train"]
    cfg["phase15_artificial"] = {"matrix_pulse": training["matrix_pulse"],
                                 "matrix_width_switch": training.get("matrix_width_switch"),
                                 "train_steps": pair_setup["train_steps"]}
    args.interval = pair_setup["validation_interval"]
    run(args, {"D-counter-rms": ConfirmedCounter}, cfg, validation_probe=fixed_pair_probe(args.task, cfg, pair_setup))


if __name__ == "__main__":
    main()
