"""Match the nominal D3/D4 update strength and diagnose the width switch."""

import argparse
from pathlib import Path

import torch

from experiments.E533.run import dataset_set, evaluate, parser as synthetic_parser, run
from experiments.E542.run import settings
from experiments.E545.run import precision_config
from experiments.E551.run import read
from experiments.E556.run import fixed_pair_probe
from experiments.E564.artificial import ConfirmedCounter
from experiments.E564.artificial_summary import results
from experiments.E562.train import ROOT
from lowbit_learning.lm.runner import write_json
from lowbit_learning.state_transition import convert_counter_width, transition
from lowbit_learning.strength import rms_displacement


class MatchedCounter(ConfirmedCounter):
    def step(self, batch):
        if self.switch and self.completed == self.switch_step:
            self.convert()
        return super().step(batch)

    @torch.no_grad()
    def convert(self):
        before = self.validation(self)["nll"]
        l1 = changed = lost = 0
        width = self.switch["new_width"]
        for name, bounds in self.codes.tensor_bounds.items():
            code = self.codes.q[name]
            updated, counter, deficit, _ = convert_counter_width(
                code, self.codes.counters[name], bounds, self.matrix_width, width, self.threshold)
            delta = updated.to(torch.int16) - code
            l1 += int(delta.abs().sum()) * self.codes.scales[name]
            changed += int(delta.count_nonzero())
            lost += int(deficit.abs().sum())
            self.codes.q[name], self.codes.counters[name] = updated, counter
        self.matrix_width = width
        self.switch_record.update(step=self.completed, before_nll=before, after_nll=self.validation(self)["nll"],
                                  real_l1=l1, moved=changed, lost_evidence=lost / width)

    @torch.no_grad()
    def update(self, gradients):
        strength = self.switch["new_strength"] if self.switch and self.completed >= self.switch_step else self.rate
        moved = pulses = clipped = clamps = elements = 0
        l1 = 0.
        for name, gradient in gradients.items():
            code = self.codes.q[name]
            scale = self.codes.scales[name]
            matrix = name in self.codes.tensor_bounds
            bounds = self.codes.tensor_bounds.get(name, self.codes.bounds)
            width = self.matrix_width if matrix else 1
            floor = self.pulse["epsilon"] if matrix else self.setting["minimum_code_rms"]
            signal, _ = rms_displacement(gradient, scale, strength if matrix else self.rate, floor)
            if name not in self.codes.counters:
                self.codes.counters[name] = torch.zeros_like(code)
            observations = {} if matrix else None
            updated = transition(code, signal, self.codes.rng, bounds, "counter", self.codes.counters[name],
                                 self.threshold, width=width, observations=observations, measure_clamp=matrix)
            delta = updated.to(torch.int16) - code
            moved += int(delta.count_nonzero())
            if matrix:
                l1 += int(delta.abs().sum()) * scale
                pulses += int(observations["threshold_count"])
                clamps += int(observations["pulse_clamp_count"])
                clipped += int((signal.abs() > 1).count_nonzero())
                elements += code.numel()
            self.codes.q[name] = updated
        self.completed += 1
        return {"changed": moved, "matrix_l1": l1, "matrix_pulses": pulses, "matrix_elements": elements,
                "matrix_boundary_clamps": clamps, "matrix_probability_clips": clipped}


def summarize(runs, plan, reference, arms):
    e556, e564 = (results(runs / exp, reference) for exp in ("E556", "E564"))
    rows = []
    for file in sorted((runs / "E566").glob("*/summary.json")):
        done = read(file)
        if done["step"] != reference["train_steps"] or done["failure"] is not None:
            continue
        arm = read(file.parent / "config.json")["phase16"]["arm"]
        if arm not in arms:
            continue
        task, seed = done["task"], done["seed"]
        base, legacy = (e556[task, seed, "D-counter-rms", .2], e556[task, seed, "D-counter", 3.2])
        low = e564[task, seed, "D-counter-rms", .05]
        final = done["curve"][-1]
        if len({r["pairs"]["sha256"] for r in (final, base[1], legacy[1], low[1])}) != 1:
            raise ValueError("Intervention pair identities differ")
        deficit = legacy[1]["context"]["distance_ge_4"]["accuracy"] - final["context"]["distance_ge_4"]["accuracy"]
        gap = final["nll"] - legacy[1]["nll"]
        switched = read(file.parent / "width-switch.json")
        trace = read(file.parent / "observations.json")
        windows = []
        for first, end in ((0, plan["switch_step"]), (plan["switch_step"], reference["train_steps"])):
            vals = trace[first:end]
            windows.append({key: sum(row[key] for row in vals) for key in
                            ("matrix_l1", "matrix_pulses", "matrix_elements",
                             "matrix_boundary_clamps", "matrix_probability_clips")})
        rows.append(dict(arm=arm, task=task, seed=seed, run_id=file.parent.name, curve=done["curve"],
                         reference={"int4_rms": base, "legacy": legacy, "e564": low}, switch=switched,
                         windows=windows, nll_gap=gap, accuracy_deficit=deficit,
                         passed=gap <= reference["max_nll_increase"] and deficit <= reference["max_accuracy_deficit"]))
    expected = {(arm, task, seed) for arm in arms for task in reference["tasks"] for seed in reference["seeds"]}
    if len(rows) != len(expected) or {(r["arm"], r["task"], r["seed"]) for r in rows} != expected:
        raise ValueError("Missing or duplicate E566 cases")
    triggers = []
    for task in reference["tasks"]:
        matched = [r for r in rows if r["task"] == task and r["arm"] == "matched"]
        jumps = [r["switch"]["after_nll"] - r["switch"]["before_nll"] for r in matched]
        if (sum(r["passed"] for r in matched) < reference["minimum_passes"]
                and sum(v >= plan["minimum_switch_nll_jump"] for v in jumps) >= reference["minimum_passes"]):
            triggers.append(task)
    return {"rows": rows, "fixed_trigger_tasks": triggers}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", required=True, type=Path)
    cli.add_argument("--stage", choices=("smoke", "main", "fixed", "summary"), required=True)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    plan = read(ROOT / "configs/experiments/E566.json")
    reference = read(ROOT / "configs/experiments" / plan["reference"])
    runs = args.drive / "runs"
    if args.stage in ("summary", "fixed"):
        comparison = summarize(runs, plan, reference, ("matched",))
        if comparison["fixed_trigger_tasks"] and args.stage == "summary":
            comparison = summarize(runs, plan, reference, ("matched", "fixed"))
        if args.stage == "summary":
            write_json(args.output, comparison)
            return
        if not comparison["fixed_trigger_tasks"]:
            print("Fixed-width diagnostic did not trigger", flush=True)
            return
    arm = "fixed" if args.stage == "fixed" else "matched"
    seeds = reference["seeds"] if args.stage != "smoke" else reference["seeds"][:1]
    for task in reference["tasks"]:
        for seed in seeds:
            cfg = precision_config(settings("E553"), 4)
            cfg["phase16"] = {"settings": plan, "arm": arm}
            cfg["phase15_artificial"] = {
                "matrix_pulse": {"width": plan["initial_width"], "epsilon": plan["matrix_floor"]},
                "matrix_width_switch": None if arm == "fixed" else {
                    "new_width": plan["narrow_width"], "new_strength": plan["narrow_strength"]},
                "train_steps": plan["smoke_updates"] if args.stage == "smoke" else plan["switch_step"] * 2,
            }
            opts = synthetic_parser("E566").parse_args([
                "--task", task, "--seed", str(seed), "--method", "D-counter-rms",
                "--rate", str(plan["initial_strength"]), "--output-root", str(runs),
                "--steps", str(plan["smoke_updates"] if args.stage == "smoke" else reference["train_steps"]),
                "--interval", str(reference["validation_interval"]),
            ])
            sets, _ = dataset_set(task, cfg["learning"], cfg["ref"])
            records = {}

            def new_model(config, seed, rate, method):
                model = MatchedCounter(config, seed, rate, method)
                model.switch_record = records
                model.validation = lambda candidate: evaluate(candidate, sets["validation"], cfg["learning"]["batch_size"])
                return model

            path = run(opts, {opts.method: new_model}, cfg, validation_probe=fixed_pair_probe(task, cfg, reference))
            write_json(path / "width-switch.json", records)
            result = read(path / "summary.json")
            if result["failure"] is not None or result["step"] != opts.steps:
                raise RuntimeError(f"E566 did not complete: {path}")


if __name__ == "__main__":
    main()
