"""Evaluate contextual rule acquisition on the existing D3/D4 splits."""

import argparse
import copy
import itertools
import json
import platform
import resource
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from experiments.E505 import run as legacy
from experiments.E508.run import train_case
from experiments.E513.probe_choices import diagnose as choices
from experiments.E513.run import ngram, targeted
from experiments.E514.run import metrics
from experiments.E515.run import move
from experiments.E518.run import PoolSurface, factory as existing_factory, proposed_step
from experiments.E519.groups import GroupedSurface, group_step, rule_mask
from landscape.context_data import generate
from landscape.joint_surface import Observation
from landscape.learning import IntegerState
from landscape.panels import write_json


def compare_fixed(kind, initial, scales, ref, settings, learning, rows, seed, smoke):
    _, integer, _ = legacy.build_arm("rbf", initial, scales, {}, learning, ref)
    state = legacy.MutableCodes(integer)
    base = state.current.astype(np.int8)
    rng = np.random.default_rng(seed + 51919)
    selected = rng.choice(len(rows), learning["batch_size"], replace=False)
    batch = rows[selected]
    with torch.no_grad():
        baseline = float(legacy.old.token_loss(integer.model, batch))
    hold = [move(base, rng, 128) for _ in range(4 if smoke else 32)]
    reserved = {(tuple(a), tuple(q)) for a, q in hold}
    history = []
    for _ in range(8 if smoke else 128):
        axes, codes = move(base, rng, 128)
        while (tuple(axes), tuple(codes)) in reserved:
            axes, codes = move(base, rng, 128)
        actual = state.evaluate(batch, (axes, codes)) - baseline
        history.append(Observation(base, axes, codes, actual))
    actual = np.asarray([state.evaluate(batch, candidate) - baseline for candidate in hold])
    result = {}
    for kind in ("additive", "joint"):
        field = PoolSurface(len(base), settings, joint=kind == "joint")
        for item in history:
            field.update(item)
        result[kind] = {"state_bytes": field.bytes(), **metrics(np.asarray([field.predict_delta(base,*item) for item in hold]), actual)}
    return {"diagnostic_forwards": 1 + len(hold) + len(history), "results": result, "train_indices": selected.tolist(),
            "observed": [{"axes": row.axes.tolist(), "codes": row.codes.tolist(), "delta": row.delta} for row in history],
            "held": [{"axes": a.tolist(), "codes": q.tolist(), "delta": float(value)} for (a,q),value in zip(hold,actual,strict=True)]}


def run(args, plan, ref, learning, settings, methods, seeds, out):
    datasets = {kind: generate(kind, ref["data"], ref["model"]["context"], plan["data_seed"])
                for kind in (["D3"] if args.smoke else plan["datasets"])}
    batch_size = learning["batch_size"]
    ngram_rows = {}
    for kind, splits in datasets.items():
        train, tags = splits["train"]
        ngram_rows[kind] = {}
        for width in plan["ngram_contexts"]:
            ngram_rows[kind][str(width)] = {}
            for split in ("validation", "test"):
                tokens, labels = splits[split]
                ngram_rows[kind][str(width)][split] = {
                    "dependent_fit": ngram(train, tokens, labels, width, ref["model"]["vocab"], tags[:,:,0]>0),
                    "all_token_fit": ngram(train, tokens, labels, width, ref["model"]["vocab"])}
        np.savez_compressed(out / f"{kind}-data.npz",
                            **{f"{part}_{name}": item for part, pair in splits.items()
                               for name, item in zip(("tokens","labels"),pair,strict=True)})
    write_json(out / "short-context.json", ngram_rows)
    torch.manual_seed(0)
    scales = legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]), *learning["int4_bounds"]).scales
    write_json(out / "lattice.json", {"scales": scales, "bounds": learning["int4_bounds"]})
    final = []
    fixed_diagnosis = []
    def factory(method, axes, settings):
        return GroupedSurface(axes) if method in plan["group_methods"] else existing_factory(method, axes, settings)
    for seed in seeds:
        torch.manual_seed(seed)
        initial = legacy.old.Decoder(**ref["model"])
        torch.save({name: p.detach().clone() for name,p in initial.named_parameters() if name not in scales},
                   out / f"seed-{seed}-fixed.pt")
        for kind, splits in datasets.items():
            def stepper(old, state, field, method, batch, rng, replay, settings):
                if method in plan["group_methods"]:
                    return group_step(kind, state, field, method, batch, rng, settings)
                return proposed_step(old, state, field, method, batch, rng, replay, settings)
            tensors = {key: torch.from_numpy(item[0]) for key,item in splits.items()}
            for key, tokens in tensors.items():
                annotation = torch.from_numpy(splits[key][1][:,1:,0]>0)
                if not torch.equal(rule_mask(tokens, kind), annotation):
                    raise ValueError(f"Rule positions disagree with the E513 {kind}/{key} generator")
            diagnostic = compare_fixed(kind, initial, scales, ref, settings, learning, tensors["train"], seed, args.smoke)
            fixed_diagnosis.append({"dataset":kind,"seed":seed,**diagnostic})
            write_json(out / "fixed-diagnostics.json", fixed_diagnosis)
            for method in methods:
                directory = out / kind / f"seed-{seed}" / method
                case_plan = plan
                if method in ("fp32", "qat"):
                    case_plan = plan | {"checkpoints": [*plan["checkpoints"], *plan["reference_checkpoints"]]}
                row = train_case(case_plan, settings, ref, learning, initial, scales, tensors, seed, kind, method, args.steps,
                                 directory, False, factory=factory, stepper=stepper)
                state = torch.load(directory / "selected.pt", weights_only=True)
                model = copy.deepcopy(initial)
                if method == "fp32":
                    model.load_state_dict(state)
                else:
                    model = IntegerState(model, state, scales, learning["int4_bounds"]).model
                row["context_metrics"] = {key: targeted(model, tensors[key], splits[key][1], batch_size)
                                          for key in ("validation","test")}
                row["choice_metrics"] = choices(model, tensors["test"], splits["test"][1],
                                                (4, 8) if kind == "D3" else (0, 8), batch_size)
                row["additional_forwards"] = {
                    "context": sum((len(tensors[key])+batch_size-1)//batch_size for key in ("validation","test")),
                    "choice": (len(tensors["test"])+batch_size-1)//batch_size}
                write_json(directory / "result.json", row)
                final.append(row)
                write_json(out / "summary.json", {"results":final})
                print(f"Completed {kind} {seed} {method}",flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    args = parser.parse_args()
    plan=json.loads((ROOT / "configs/experiments/E519.json").read_text())
    ref=json.loads((ROOT / plan["reference"]).read_text())
    learning=json.loads((ROOT / plan["learning"]).read_text())
    settings=json.loads((ROOT / plan["surface"]).read_text()) | {k:plan[k] for k in ("pool_size","joint_width","state_budget")}
    args.steps=args.steps or (4 if args.smoke else 512 if args.pilot else 2048)
    seeds=args.seeds or ([plan["pilot_seed"]] if args.smoke or args.pilot else plan["seeds"])
    methods=args.methods or (["qat","pool-joint-gibbs",*plan["group_methods"]] if args.smoke else
                             [*plan["reference_methods"],"pool-gibbs","pool-joint-gibbs",*plan["group_methods"]])
    if args.smoke:
        plan["probe_count"]=2
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    now=datetime.now(timezone.utc)
    out=args.output_root / "E519" / f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out / "config.json", {"plan":plan,"settings":settings,"reference":ref,"learning":learning,
                                     "seeds":seeds,"steps":args.steps,"methods":methods,"smoke":args.smoke,"pilot":args.pilot})
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "device":"cpu","torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),"started_at":now.isoformat()}
    write_json(out / "metadata.json", meta)
    try:
        run(args,plan,ref,learning,settings,methods,seeds,out)
        meta["status"]="completed"
    except BaseException as error:
        meta.update(status="failed",error=repr(error))
        raise
    finally:
        meta.update(ended_at=datetime.now(timezone.utc).isoformat(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write_json(out / "metadata.json", meta)
    print(out.resolve())


if __name__ == "__main__":
    main()
