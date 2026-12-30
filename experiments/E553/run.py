"""Run the E546 synthetic tasks with the selected tensor-RMS update."""

from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import dataset_set, engine, parser, run
from experiments.E542.run import settings
from experiments.E545.run import precision_config
from landscape.panels import write_json
from lowbit_learning.counter_study import CounterStudy
from lowbit_learning.strength import rms_displacement


class AdaptiveCounter(CounterStudy):
    def signal(self, gradient, scale):
        result, _ = rms_displacement(gradient, scale, self.rate, self.setting["minimum_code_rms"])
        return result


@torch.no_grad()
def d2_slices(model, rows, vocab, batch):
    statistics = dict.fromkeys((1, 3))
    samples = {k: [] for k in statistics}
    for sequence in rows.split(batch):
        target = sequence[:, 1:]
        offset = (target - sequence[:, :-1]) % vocab
        logits = model.logits(sequence[:, :-1])
        nll = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")
        correct = logits.argmax(-1) == target
        for key in samples:
            selected = offset == key
            samples[key].append(torch.stack((nll[selected], correct[selected])).T)
    for key, values in samples.items():
        values = torch.cat(values)
        statistics[key] = {"tokens": len(values), "nll": float(values[:, 0].mean()),
                           "accuracy": float(values[:, 1].mean())}
    return statistics


def main():
    cli = parser("E553")
    args = cli.parse_args()
    config = precision_config(settings("E553"), 4)
    methods = {"D-counter-rms": AdaptiveCounter}
    path = run(args, methods, config)
    if args.task == "D2":
        state = torch.load(path / "checkpoint.pt", weights_only=False, map_location="cpu")
        model = engine(args.method, config, args.seed, args.rate, methods)
        model.load_state_dict(state["model"])
        sets, _ = dataset_set("D2", config["learning"], config["ref"])
        result = d2_slices(model, sets["validation"], config["ref"]["model"]["vocab"], config["learning"]["batch_size"])
        write_json(path / "frequency-slices.json", result)


if __name__ == "__main__":
    main()
