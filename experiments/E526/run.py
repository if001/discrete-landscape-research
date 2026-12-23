"""Compare proposal direction, realized displacement, and field-guided selection."""

import argparse
import gzip
import itertools
import json
import platform
import resource
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from experiments.E505 import run as legacy
from experiments.E514.run import metrics, write_json
from experiments.E518.run import factory
from experiments.E520.checkpoints import archive_digest
from experiments.E525.run import dataset_set, init_compact, lattice_for
from experiments.E526.replay import source_states
from landscape.compact_field import CompactField
from landscape.energy_proposals import choose
from landscape.field_grouping import groups_for, group_index
from landscape.joint_surface import Observation
from landscape.matched_moves import matched_pool


FIELDS = ("pool-gibbs", "pool-joint-gibbs", "compact-additive", "compact-joint")


def files():
    configs = ROOT / "configs" / "experiments"
    read = lambda name: json.loads((configs / f"{name}.json").read_text())
    plan, learning, ref = read("E526"), read("E501"), read("E000")
    e525 = read("E525")
    settings = read("E505") | {key: e525[key] for key in ("joint_width", "state_budget", "compact_ratio", "scales")}
    return plan, learning, ref, settings


def geometry(integer):
    sizes = [integer.codes[name].numel() for name in integer.names]
    scales = np.repeat([integer.scales[name] for name in integer.names], sizes)
    groups = groups_for(integer.names, sizes, "function")
    return scales, list(groups), group_index(groups, len(scales))


def make_field(name, integer, settings, seed):
    if name == "zero":
        return None
    if name.startswith("compact"):
        return init_compact(name, integer, settings, seed)[0]
    return factory(name, len(legacy.MutableCodes(integer).current), settings)


def update(field, base, axes, codes, delta):
    if field is None:
        return
    if isinstance(field, CompactField):
        field.update(base, axes, codes, delta)
    else:
        field.update(Observation(base, axes, codes, delta))


def scores(field, base, moves):
    return np.asarray([0. if field is None else field.predict_delta(base, a, q) for a, q, _ in moves])


@torch.no_grad()
def observe(state, batch, moves):
    anchor = float(legacy.old.token_loss(state.integer.model, batch))
    return np.array([state.evaluate(batch, (a, q)) - anchor for a, q, _ in moves])


def records(base, moves, labels, **observations):
    return [{"axes": a.tolist(), "codes": q.tolist(), "l0": len(a), "l2": norm,
             "positive_axes": int((q > base[a]).sum()), "code_shifts": np.bincount(q.astype(int)-base[a]+15,minlength=31).tolist(),
             "group_counts": np.bincount(labels[a], minlength=int(labels.max())+1).tolist(),
             **{name: float(values[i]) for name, values in observations.items()}}
            for i, (a, q, norm) in enumerate(moves)]


def fit_diagnostics(archive, task, seed, plan, learning, ref, settings, out, directions):
    state, states, reserved, historical, provenance = source_states(
        archive, task, seed, plan["source_method"], plan["checkpoint_steps"])
    data, _ = dataset_set(task, learning, ref)
    train = data["train"]
    scales, groups, labels = geometry(state.integer)
    batch_size = learning["batch_size"]
    remaining = np.setdiff1d(np.arange(len(train)), reserved)
    result = []
    all_axes = np.arange(len(scales))
    for step, base in states.items():
        state.set(all_axes, base, accepted=True)
        held = np.asarray(reserved)
        fit_rows, source_rows = np.random.default_rng([seed, 526, step]).choice(
            remaining, (2, batch_size), replace=False)
        for key, target in plan["displacements"].items():
            size = int(key)
            fit, _ = matched_pool(base, scales, size, target, plan["fixed_fit_count"], "iid",
                                  np.random.default_rng([seed, step, size, 52601]))
            fit_delta = observe(state, train[fit_rows], fit)
            fields = {name: make_field(name, state.integer, settings, seed) for name in ("zero", *FIELDS)}
            for (a, q, _), delta in zip(fit, fit_delta, strict=True):
                for field in fields.values():
                    update(field, base, a, q, delta)
            for direction in directions:
                moves, blocks = matched_pool(base, scales, size, target, plan["oracle_size"], direction,
                                             np.random.default_rng([seed, step, size, 52602]))
                truth = observe(state, train[source_rows], moves)
                transfer = observe(state, train[held], moves)
                count = plan["pool_size"]
                short = truth[:count]
                predicted = {name: scores(field, base, moves[:count]) for name, field in fields.items()}
                comparisons = []
                for name, prediction in predicted.items():
                    measures = metrics(prediction, short)
                    measures["rmae"] = measures["mae"]/float(np.mean(np.abs(short))) if np.abs(short).mean()>1e-10 else None
                    for policy, queries in itertools.product(("uniform", "minimum", "gibbs"), plan["queries"]):
                        rng = np.random.default_rng([seed, step, size, 52603, queries])
                        indexes = choose(prediction, queries, policy, rng)
                        pick = indexes[np.argmin(short[indexes])]
                        comparisons.append({"field": name, "policy": policy, "queries": queries,
                                            "selected": indexes.tolist(), "winner": int(pick),
                                            "regret": float(short[pick]-short.min()),
                                            "transfer_regret": float(transfer[pick]-transfer[:count].min()),
                                            "winner_transfer_delta": float(transfer[pick]), **measures})
                case = {"dataset": task, "seed": seed, "step":step, "direction":direction,
                        "l0_target": size, "l2_target": target, "group_names": groups, "provenance": provenance,
                        "fit_batch":fit_rows.tolist(),"source_batch":source_rows.tolist(),"transfer_batch":held.tolist(),
                        "fits":records(base,fit,labels,delta=fit_delta),
                        "candidates":records(base,moves,labels,delta=truth,transfer_delta=transfer),
                        "orthogonality":blocks, "comparisons":comparisons, "forward_count": 2*(len(moves)+1),
                        "fit_forwards_shared_across_directions":len(fit)+1}
                path = out / f"{task}-{seed}-{step}-{size}-{direction}.json"
                write_json(path, case)
                result.append({"dataset":task,"seed":seed,"step":step,"direction":direction,"panel":path.name,
                               "l0":size,"l2_target":target,"mean_l2":float(np.mean([x[2] for x in moves])),
                               "oracle32":float(short.min()),"oracle128":float(truth.min()),
                               "improved32":float(np.mean(short<0)),"follow32":float(np.mean(transfer[:count][short<0]<0)) if (short<0).any() else None,
                               "historical_nll":historical})
    return result


# Matched confirmation retains a fixed 2x2 comparison of direction and use of the field.
ARMS = {
    "iid-uniform": ("iid", "zero", "uniform", "frozen"),
    "orthogonal-uniform": ("orthogonal", "zero", "uniform", "frozen"),
    "disjoint-uniform": ("disjoint", "zero", "uniform", "frozen"),
    "disjoint-gibbs": ("disjoint", "compact-joint", "gibbs", "keep"),
    "iid-gibbs": ("iid", "compact-joint", "gibbs", "keep"),
    "orthogonal-gibbs": ("orthogonal", "compact-joint", "gibbs", "keep"),
    "iid-gibbs-reset": ("iid", "compact-joint", "gibbs", "reset"),
    "iid-gibbs-frozen": ("iid", "compact-joint", "gibbs", "frozen"),
    "iid-uniform-reset": ("iid", "compact-joint", "uniform", "reset"),
    "iid-additive-gibbs": ("iid", "pool-gibbs", "gibbs", "keep"),
    "iid-rbf-gibbs": ("iid", "pool-joint-gibbs", "gibbs", "keep")
}


def closed(task, seed, size, query_count, arm, steps, plan, learning, ref, settings, out):
    direction, name, policy, retention = ARMS[arm]
    data, _ = dataset_set(task, learning, ref)
    torch.manual_seed(0)
    calibration = legacy.old.Decoder(**ref["model"])
    matrix = legacy.old.DiscreteWeights(calibration, *learning["int4_bounds"]).scales
    scales, centers = lattice_for(calibration, matrix, False)
    torch.manual_seed(seed)
    initial = legacy.old.Decoder(**ref["model"])
    model, integer, _ = legacy.build_arm("rbf", initial, scales, centers, learning, ref)
    state = legacy.MutableCodes(integer)
    scale, groups, labels = geometry(integer)
    field = make_field(name, integer, settings, seed)
    target = plan["displacements"][str(size)]
    batch_rng = np.random.default_rng([seed, 52620])
    proposal_rng = np.random.default_rng([seed, 52617])
    selection_rng = np.random.default_rng([seed, 52619])
    batch_size = learning["batch_size"]
    history = []
    forwards, elapsed = 0, 0.
    visited = np.zeros(len(scale), dtype=bool)
    trials, matched = 0, 0
    l2_sum, cosine_sum = 0., 0.
    out.mkdir(parents=True)
    with gzip.open(out/"observations.jsonl.gz", "wt", compresslevel=3) as trace:
        for i in range(steps+1):
            if i in (0, 128, 280, steps) or forwards == plan["confirm_forwards"]:
                performance = legacy.old.metrics(model, data["validation"], batch_size)
                history.append({"step":i, "forwards":forwards, "seconds":elapsed, **{key:value for key,value in performance.items() if key!="forwards"}})
            if i == steps:
                break
            tick = perf_counter()
            batch_idxs = batch_rng.choice(len(data["train"]), batch_size, replace=False)
            batch = data["train"][batch_idxs]
            base = state.current.copy()
            if retention == "reset":
                field.reset()
            moves, blocks = matched_pool(base, scale, size, target, plan["pool_size"], direction, proposal_rng)
            cosine_sum += np.mean([b["mean_abs_cosine"] for b in blocks])
            prediction = scores(field,base,moves) if policy != "uniform" else np.zeros(len(moves))
            indexes = choose(prediction, query_count, policy, selection_rng)
            selected = [moves[index] for index in indexes]
            truth = observe(state,batch,selected)
            forwards += query_count+1
            for (axes,codes,l2), delta in zip(selected,truth,strict=True):
                visited[axes] = True
                matched += abs(l2/target-1) <= plan["relative_l2_tolerance"]
                l2_sum += l2
                if retention != "frozen":
                    update(field,base,axes,codes,delta)
            trials += query_count
            best = int(np.argmin(truth))
            accepted = []
            if truth[best] < 0:
                a,q,_ = selected[best]
                state.set(a,q,accepted=True)
                accepted = a.tolist()
            elapsed += perf_counter()-tick
            trace.write(json.dumps({"step":i+1,"batch":batch_idxs.tolist(),"forwards":query_count+1,
                                    "accepted_axes":accepted,"candidates":records(base,selected,labels,delta=truth,
                                                                                  predicted=prediction[indexes])})+"\n")
    torch.save({"codes":integer.codes,
                "field":None if field is None else {k:torch.from_numpy(v) for k,v in field.state_dict().items()},
                "rng":{k:v.bit_generator.state for k,v in (("batch",batch_rng),("proposal",proposal_rng),("selection",selection_rng))}},out/"end-state.pt")
    return {"dataset":task,"seed":seed,"arm":arm,"l0":size,"target":target,"queries":query_count,
            "observations":trials,"in_l2_range":float(matched/trials),"mean_l2":l2_sum/trials,
            "mean_abs_cosine":float(cosine_sum/steps),"coverage":float(visited.mean()),"group_names":groups,
            "forwards":forwards,"loss_tokens":forwards*batch_size*(data["train"].shape[1]-1),
            "case":str(out.parent.name+"/"+out.name),"validation":history}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fixed","pilot","confirm","smoke"))
    parser.add_argument("--drive-root", type=Path)
    parser.add_argument("--output-root", type=Path, default=ROOT/"runs")
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--sizes", type=int, nargs="+", choices=(128,256))
    parser.add_argument("--arms", nargs="+", choices=ARMS)
    parser.add_argument("--queries", type=int, nargs="+", choices=(4,8))
    parser.add_argument("--directions", nargs="+", choices=("iid","orthogonal","disjoint"), default=["iid","orthogonal","disjoint"])
    args = parser.parse_args()
    plan, learning, ref, settings = files()
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    out = args.output_root/"E526"/f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    config = vars(args)|{"drive_root":str(args.drive_root),"output_root":str(args.output_root)}
    write_json(out/"config.json",{"arguments":config,"plan":plan,"reference":ref,"learning":learning,"settings":settings})
    meta = {"commit":subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT,text=True).strip(), "status":"running",
            "device":"cpu", "torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform()}
    write_json(out/"metadata.json",meta)
    try:
        rows = []
        tasks = args.tasks or (["D1"] if args.mode=="smoke" else plan["datasets"])
        seeds = args.seeds or ([plan["pilot_seed"]] if args.mode in ("smoke","pilot") else plan["seeds"])
        if args.mode == "fixed":
            archive_dir = args.drive_root/"runs"/"E525"
            for group, (filename, digest) in plan["source_archives"].items():
                selected = [t for t in tasks if (t in ("D1","D2")) == (group=="d12")]
                if not selected:
                    continue
                path=archive_dir/filename
                if archive_digest(path) != digest:
                    raise ValueError(f"Unexpected source archive: {path}")
                with ZipFile(path) as archive:
                    for task,seed in itertools.product(selected,seeds):
                        rows.extend(fit_diagnostics(archive,task,seed,plan,learning,ref,settings,out,args.directions))
                        write_json(out/"summary.json",rows)
                        print(f"Completed {task} {seed} fixed",flush=True)
        else:
            sizes = args.sizes or ([128] if args.mode=="smoke" else [128,256])
            queries = args.queries or ([4] if args.mode=="smoke" else [4,8] if args.mode=="pilot" else [8])
            arms = args.arms or (["iid-uniform","iid-gibbs"] if args.mode=="smoke" else list(ARMS))
            for task,seed,size,count,arm in itertools.product(tasks,seeds,sizes,queries,arms):
                steps = 4 if args.mode=="smoke" else plan["pilot_steps"] if args.mode=="pilot" else plan["confirm_forwards"]//(count+1)
                row = closed(task,seed,size,count,arm,steps,plan,learning,ref,settings,
                             out/f"{task}-seed-{seed}"/f"{size}-{count}-{arm}")
                rows.append(row)
                write_json(out/"summary.json",rows)
                print(f"Completed {task} {seed} {size} {count} {arm}",flush=True)
        meta["status"]="completed"
    except BaseException as error:
        meta.update(status="failed",error=repr(error))
        raise
    finally:
        meta["peak_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        write_json(out/"metadata.json",meta)
    print(out.resolve(),flush=True)


if __name__=="__main__":
    main()
