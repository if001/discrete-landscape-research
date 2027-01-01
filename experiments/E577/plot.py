"""Plot measured NLL by training FLOPs and input tokens for the E577 report."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--metrics", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    results = json.loads(args.metrics.read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), sharey=True, constrained_layout=True)
    for arm, label, color in (("R0", "AdamW", "#2462a0"), ("P15", "P15", "#a24123")):
        for size, curve, style in (
            ("16.9M", results[arm]["done"]["curve"], "-"),
            ("97.6M", results[arm]["large"][arm]["curve"], "--"),
        ):
            name = f"{size} {label}"
            nll = [point["nll"] for point in curve]
            for axis, key, unit in zip(axes, ("core_flops", "input_tokens"), (1e15, 1e6)):
                axis.plot([point["compute"][key] / unit for point in curve], nll, style,
                          color=color, marker="o", markersize=3.5, label=name)
    for axis, label in zip(axes, ("Logical training FLOPs (PFLOPs)", "Input tokens (millions)")):
        axis.set_xlabel(label)
        axis.grid(alpha=.26)
    axes[0].set_ylabel("Validation NLL (nats)")
    axes[0].legend(loc="best", frameon=False)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
