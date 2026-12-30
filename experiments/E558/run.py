"""Evaluate a fixed calibration grid against trained tensor and row grids."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
from uuid import uuid4

import torch

from experiments.E548.sweep import stage_data
from lowbit_learning.lm.data import Packs
from lowbit_learning.lm.learning import Learner
from lowbit_learning.lm.runner import evaluate, gpu_memory, write_json


ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def project(model, original, saved, arm):
    metrics = {}
    for name, p in model.named_parameters():
        reference = original[name].to(p.device)
        center = saved["centers"].get(name, 0.0)
        low, high = (-8, 7)
        scale = p.new_tensor(saved["scales"][name])
        if p.ndim == 2 and arm not in ("fixed-int4", "FP32"):
            low, high = (-128, 127) if arm == "tensor-int8" else (low, high)
            magnitude = reference.abs()
            magnitude = magnitude.amax(1, keepdim=True) if arm == "row-int4" else magnitude.amax()
            scale = torch.where(magnitude > 0, magnitude / high, scale)
        if arm == "FP32":
            p.copy_(reference)
            continue
        raw = ((reference - center) / scale).round()
        codes = raw.clamp(low, high)
        p.copy_(codes * scale + center)
        deviation = (p - reference).square()
        row_errors = deviation.mean(dim=1).sqrt() if p.ndim == 2 else deviation.mean().sqrt().view(1)
        quantiles = torch.quantile(row_errors, row_errors.new_tensor([.1, .5, .9]))
        values = torch.stack((deviation.sum(), (codes == 0).count_nonzero(),
                              ((codes == low) | (codes == high)).count_nonzero(),
                              ((raw < low) | (raw > high)).count_nonzero(),
                              scale.min(), scale.max(), *quantiles)).cpu().tolist()
        metrics[name] = {"elements": p.numel(), "scale_count": scale.numel(), "center": center,
                         "bounds": [low, high], **dict(zip(("squared_error_sum", "zero_count", "boundary_count",
                         "clipped_count", "min_scale", "max_scale", "row_error_p10", "row_error_p50",
                         "row_error_p90"), values, strict=True))}
    return metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    args = cli.parse_args()
    plan = json.loads((ROOT / "configs/experiments/E558.json").read_text())
    device = torch.device("cuda")
    if torch.cuda.get_device_name(device) != plan["gpu"]:
        raise ValueError("Incorrect GPU for the post-training comparison")

    base = json.loads((ROOT / "configs/experiments/E548.json").read_text())
    dataset = stage_data(args.drive / "data" / base["data"]["version"], args.cache)
    packs = Packs(dataset)
    if packs.identity != plan["dataset_sha256"]:
        raise ValueError("Dataset identity differs")
    val = packs.split("validation")
    micro = base["train"]["microbatch_sequences"]
    torch.backends.cuda.matmul.allow_tf32 = base["train"]["allow_tf32"]
    torch.backends.cudnn.allow_tf32 = base["train"]["allow_tf32"]

    root = args.drive / "runs"
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-post-training-" + uuid4().hex[:8]
    out = root / "E558" / run_id
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "metadata.json", {"plan": plan, "run_id": run_id, "dataset_sha256": packs.identity,
       "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
       "commit": subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()})
    results = []
    for seed_text, source_id in plan["source_runs"].items():
        seed = int(seed_text)
        source = root / "E548" / source_id
        saved = json.loads((source / "config.json").read_text())
        recorded = json.loads((source / "done.json").read_text())
        for step in plan["checkpoints"]:
            weights_path = source / f"checkpoint-{step:07d}.pt"
            loaded = torch.load(weights_path, map_location="cpu", weights_only=True)
            ident = loaded["identity"]
            expected = (seed, "R0", base["model"], packs.identity, plan["gpu"], str(torch.__version__))
            actual = (ident["seed"], ident["method"], ident["model"], ident["dataset_sha256"],
                      ident["environment"]["gpu"], ident["environment"]["torch"])
            if actual != expected or loaded["step"] != step:
                raise ValueError(f"Reference mismatch in {weights_path}")
            learner = Learner(base["model"], seed, "R0", ident["rate"], device)
            original = loaded["learner"]["model"]
            reference = next(p for p in recorded["curve"] if p["step"] == step)
            for arm in plan["methods"]:
                torch.cuda.reset_peak_memory_stats(device)
                detail = project(learner.model, original, saved, arm)
                score = evaluate(learner, val, packs.manifest["eos"], micro)
                if arm == "FP32" and abs(score["nll"] - reference["nll"]) > plan["baseline_nll_tolerance"]:
                    raise ValueError(f"Original evaluation did not reproduce: {seed}/{step}")
                row = {"seed": seed, "step": step, "tokens": loaded["tokens"], "method": arm,
                       "source_checkpoint": str(weights_path), "delta_nll": score["nll"] - reference["nll"],
                       "gpu_memory": gpu_memory(device), **score}
                write_json(out / f"{seed}-{step}-{arm}.json", row | {"per_tensor": detail})
                results.append(row)
                print(json.dumps(row), flush=True)
            del learner
    write_json(out / "done.json", {"run_id": run_id, "rows": results})


if __name__ == "__main__":
    main()
