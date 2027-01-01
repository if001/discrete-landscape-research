"""Compare 97.6M fixed-grid QAT with the matched E572 AdamW and P15 runs."""

import argparse
import math
from functools import partial
from pathlib import Path

import torch

from experiments.E548.sweep import stage_data
from experiments.E551.run import read
from experiments.E562.train import ROOT
from experiments.E572.run import setup, summary
from lowbit_learning.lm.compute_accounting import DecoderCompute
from lowbit_learning.lm.learning import Learner, encode
from lowbit_learning.lm.runner import execute, write_json


QATLearner = partial(Learner, qat_match_discrete_initialization=True)


def verify_initial_grid(model, seed, rate, p15_config, device):
    settings = p15_config["train"]
    p15 = Learner(model, seed, "D-counter-rms", .05, device, finer_matrix_grid=True,
                 minimum_code_rms=settings["minimum_code_rms"], matrix_pulse=settings["matrix_pulse"])
    qat = QATLearner(model, seed, "R1", rate, device, finer_matrix_grid=True)
    assert qat.scales == p15.scales and qat.centers == p15.centers
    assert qat.tensor_bounds == p15.tensor_bounds
    matrices = vectors = 0
    for name, master in qat.model.named_parameters():
        values = p15.codes.q[name]
        scale, offset = qat.scales[name], qat.centers.get(name, 0.)
        bounds = qat.tensor_bounds.get(name, (-8, 7))
        assert torch.equal(encode(master.detach(), scale, offset, bounds), values), name
        assert torch.equal(values.float() * scale + offset, master.detach()), name
        if master.ndim == 2:
            matrices += 1
        else:
            vectors += 1
    return {"checked_matrices": matrices, "checked_vectors": vectors, "parameters": qat.parameters}


def compare(runs, plan, reference_plan, qat_run):
    reference = summary(runs, reference_plan, plan["seed"], plan["tokens"])
    qat_done = read(qat_run / "done.json")
    qat_config = read(qat_run / "config.json")
    identity = qat_config["training_identity"]
    assert qat_config["parameters"] == plan["expected_parameters"]
    same = ("dataset_sha256", "model", "seed", "batch", "microbatch", "warmup", "environment")
    reference_curves = {}
    for arm, row in reference["rows"].items():
        base = row["config"]["training_identity"]
        if any(base[key] != identity[key] for key in same):
            raise ValueError(f"E575 and E572 {arm} training conditions differ")
        reference_curves[arm] = row["done"]["curve"]
    p15_cfg = reference["rows"]["P15"]["config"]
    for key in ("scales", "centers", "initial_quantization"):
        if qat_config[key] != p15_cfg[key]:
            raise ValueError(f"Initial QAT/P15 mismatch in {key}")
    model_compute = DecoderCompute.from_specification(identity["model"])
    comparisons = []
    for r0, p15, qat in zip(reference_curves["R0"], reference_curves["P15"], qat_done["curve"], strict=True):
        for key in ("step", "tokens", "evaluation_tokens"):
            if r0[key] != p15[key] or r0[key] != qat[key]:
                raise ValueError(f"Unmatched learning or evaluation position: {key}")
        budget = model_compute.snapshot(qat["step"] * identity["batch"], identity["model"]["context"])
        if budget != qat["compute"]:
            raise ValueError("QAT accounting and reconstructed E572 compute differ")
        comparisons.append({"step": qat["step"], "tokens": qat["tokens"], "compute": budget,
                            "R0": r0, "P15": p15, "QAT": qat,
                            "qat_adamw_ppl_ratio": math.exp(qat["nll"] - r0["nll"]),
                            "p15_minus_qat_nll": p15["nll"] - qat["nll"]})
    support = comparisons[-1]["qat_adamw_ppl_ratio"] <= plan["near_adamw_ppl_ratio"]
    return {"qat_run": str(qat_run), "qat_done": qat_done, "qat_config": qat_config,
            "qat_progress": read(qat_run / "progress.json"), "reference": reference,
            "comparisons": comparisons, "near_adamw": support}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--stage", choices=("smoke", "main"), required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    plan = read(ROOT / "configs/experiments/E575.json")
    reference_plan, _, config, _, _ = setup("P15", plan["tokens"])
    source = args.drive / "data" / config["data"]["version"]
    data = stage_data(source, args.cache)
    if data.name != plan["expected_packs_sha256"]:
        raise ValueError("Dataset manifest differs from E548/E572")
    runs = args.drive / "runs"
    device = torch.device(args.device)
    grid = verify_initial_grid(config["model"], plan["seed"], plan["rate"], config, device)
    if grid["parameters"] != plan["expected_parameters"]:
        raise ValueError("Unexpected model size")
    config["train"].pop("matrix_pulse")
    config["train"].pop("matrix_width_switch")
    config["train"]["compute_accounting"] = True
    config.pop("phase17_scale")
    config["phase18_qat"] = plan
    torch.cuda.empty_cache()
    run = execute(config, "E575", data, runs, "R1", plan["seed"], plan["rate"], args.stage, args.device, args.resume,
                  learner_factory=QATLearner)
    result = {"stage": args.stage, "grid": grid, "run": str(run), "done": read(run / "done.json")}
    if args.stage == "main":
        result["comparison"] = compare(runs, plan, reference_plan, run)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
