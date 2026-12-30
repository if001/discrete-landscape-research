"""Run C2 and C3 on the D3/D4 tasks selected by the E556 gate."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch

from experiments.E533.run import parser, run
from experiments.E542.run import settings
from experiments.E545.run import precision_config
from experiments.E553.run import AdaptiveCounter
from experiments.E556.run import fixed_pair_probe
from lowbit_learning.interfaces import Adam, nll
from lowbit_learning.state_transition import residual_transition
from lowbit_learning.strength import continuous_rms_delta


ROOT = Path(__file__).resolve().parents[2]


class ContinuousQAT(Adam):
    def __init__(self, config, seed, rate, _method):
        super().__init__(config, seed, rate, "R1")
        self.strength = rate
        self.floor = config["counter_study"]["methods"]["D-counter-rms"]["minimum_code_rms"]

    def step(self, batch):
        self.model.zero_grad(set_to_none=True)
        loss = nll(self.logits(batch[:, :-1]), batch[:, 1:])
        loss.backward()
        with torch.no_grad():
            for name, p in self.model.model.named_parameters():
                if p.grad is not None:
                    delta, _ = continuous_rms_delta(p.grad, self.model.scales[name], self.strength, self.floor)
                    p.add_(delta)
                    p.grad = None
            self.model.project()
        return {"full_f": 1, "full_b": 1, "loss": float(loss.detach())}


class ResidualCounter(AdaptiveCounter):
    def __init__(self, config, seed, rate, _method):
        super().__init__(config, seed, rate, "D-counter-rms")

    @torch.no_grad()
    def update(self, gradients):
        changed, cancelled, evidence, boundary = 0, 0, 0, 0
        for name, grad in gradients.items():
            q = self.codes.q[name]
            if name not in self.codes.counters:
                self.codes.counters[name] = torch.zeros_like(q, dtype=torch.float32)
            obs = {}
            after = residual_transition(q, self.signal(grad, self.codes.scales[name]), self.codes.bounds,
                                        self.codes.counters[name], self.threshold, observations=obs)
            changed += int((after != q).count_nonzero())
            cancelled += int(obs["cancelled_count"])
            evidence += int(obs["evidence_count"])
            boundary += int(obs["boundary_discard_count"])
            self.codes.q[name] = after
        return {"changed": changed, "cancellations": cancelled, "evidence": evidence, "boundary_discards": boundary}

    def memory(self):
        result = super().memory()
        result["counter"]["logical_bits"] = result["counter"]["actual_bytes"] * 8
        return result


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--stage", choices=("smoke", "main", "summary"), required=True)
    args = p.parse_args()
    plan = read(ROOT / "configs/experiments/E557.json")
    e556 = read(ROOT / "configs/experiments/E556.json")
    expected = [(task, seed, strength, method) for task, strength in plan["artificial_strengths"].items()
                for seed in e556["seeds"] for method in ("RMS-QAT", "RMS-residual")]
    if args.stage == "smoke":
        task, _, strength, _ = expected[0]
        for method in ("RMS-QAT", "RMS-residual"):
            subprocess.run(training_command(args.runs, task, 557100, strength, method, 8), check=True, cwd=ROOT)
        return
    rows = {}
    for f in (args.runs / "E557").glob("*/summary.json"):
        row = read(f)
        if row["step"] == e556["train_steps"] and row["failure"] is None and (f.parent / "checkpoint.pt").is_file():
            rows[row["task"], row["seed"], row["lr"], row["method"]] = row | {"run_id": f.parent.name}
    if args.stage == "summary":
        print(json.dumps([rows[key] for key in expected], allow_nan=False))
        return
    for task, seed, strength, method in expected:
        if (task, seed, strength, method) not in rows:
            subprocess.run(training_command(args.runs, task, seed, strength, method, e556["train_steps"]),
                           check=True, cwd=ROOT)


def training_command(runs, task, seed, strength, method, steps):
    return [sys.executable, "-m", "experiments.E557.artificial", "train", "--task", task,
            "--seed", str(seed), "--rate", str(strength), "--method", method, "--steps", str(steps),
            "--output-root", str(runs)]


if __name__ == "__main__":
    if sys.argv[1:2] == ["train"]:
        cli = parser("E557")
        options = cli.parse_args(sys.argv[2:])
        options.interval = 512
        config = precision_config(settings("E553"), 4)
        pair_setup = read(ROOT / "configs/experiments/E556.json")
        config["phase14"] = read(ROOT / "configs/experiments/E557.json")
        run(options, {"RMS-QAT": ContinuousQAT, "RMS-residual": ResidualCounter}, config,
            validation_probe=fixed_pair_probe(options.task, config, pair_setup))
    else:
        main()
