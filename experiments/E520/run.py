"""Decompose discrete exploration error under matched candidate and transfer panels."""

import argparse
import copy
import itertools
import json
import platform
import resource
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path
from datetime import datetime, timezone
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from experiments.E505 import run as legacy
from experiments.E514.run import metrics, write_json
from experiments.E515.run import move
from experiments.E516.run import direction_moves, group_values
from experiments.E517.run import candidate_pool
from experiments.E519.groups import GroupedSurface, rule_mask
from experiments.E520.checkpoints import archive_digest, checkpoint_states
from landscape.context_data import generate
from landscape.energy_proposals import choose
from landscape.joint_surface import JointSurface, Observation
from landscape.learning import IntegerState, datasets_for


class ComposedRows:
    def __init__(self, surface):
        self.values = self
        self.surface = surface

    def __getitem__(self, axes):
        return self.surface.rows(axes)


def candidate_key(axes, codes):
    return tuple(sorted(zip(map(int, axes), map(int, codes), strict=True)))


@torch.no_grad()
def evaluate(state, batch, task, change=None):
    if change is not None:
        axes, codes = change
        state.set(axes, codes)
    try:
        logits = state.integer.model(batch[:, :-1])
        nll = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))
        if task not in ("D3", "D4"):
            return np.array([float(nll)]), np.ones(1)
        mask = rule_mask(batch, task)
        parts, weights = group_values(logits, batch, mask, False)
        low, high = (4, 8) if task == "D3" else (0, 8)
        scores = logits[mask]
        conditional = F.cross_entropy(scores[:, low:high], batch[:, 1:][mask] - low)
        mass = torch.logsumexp(scores, -1) - torch.logsumexp(scores[:, low:high], -1)
        return np.array([float(nll), *parts.tolist(), float(conditional), float(mass.mean())]), weights
    finally:
        if change is not None:
            state.set(axes, state.current[axes])


def fit_fields(state, batch, task, observations, rng, plan):
    anchor, weights = evaluate(state, batch, task)
    base = state.current.astype(np.int8)
    models = {"additive": JointSurface(len(base)),
              "joint": JointSurface(len(base), joint_width=plan["joint_width"], max_bytes=plan["state_budget"])}
    if task in ("D3", "D4"):
        models["group"] = GroupedSurface(len(base))
        models["group"].weights = weights
    seen = {}
    while len(seen) < observations:
        axes, codes = move(base, rng, plan["proposal_axes"])
        key = candidate_key(axes, codes)
        if key in seen:
            continue
        value, _ = evaluate(state, batch, task, (axes, codes))
        delta = value - anchor
        seen[key] = delta.tolist()
        for method, model in models.items():
            if method == "group":
                model.observe(base, axes, codes, delta[1:3], group=True)
            else:
                model.update(Observation(base, axes, codes, float(delta[0])))
    return models, seen, observations + 1


def pool_for(name, field, base, count, rng, seen, axes):
    result = []
    if name == "orthogonal":
        block_rng = np.random.default_rng(rng.integers(2**32))
        while len(result) < count:
            result.extend(direction_moves("orthogonal256", base, 8, block_rng, None))
    elif name == "uniform":
        result = [move(base, rng, axes) for _ in range(count)]
    else:
        if name == "group-composed":
            field = ComposedRows(field)
        result = candidate_pool(field, base, count, rng, rng)
    used = set(seen)
    unique = []
    for a, q in result:
        key = candidate_key(a, q)
        while not len(a) or key in used:
            a, q = move(base, rng, axes)
            key = candidate_key(a, q)
        used.add(key)
        unique.append((a, q))
    return unique


def oracle_panels(state, source, transfer, task, fitted, seen, plan, seed):
    anchor, weights = evaluate(state, source, task)
    other, _ = evaluate(state, transfer, task)
    base = state.current.astype(np.int8)
    proposals = {"uniform": fitted["additive"], "orthogonal": fitted["additive"], "guided": fitted["additive"]}
    if "group" in fitted:
        fitted["group"].weights = weights
        proposals.update({"group-legacy": fitted["group"], "group-composed": fitted["group"]})
    scaler = np.concatenate([np.full(state.integer.codes[n].numel(), state.integer.scales[n])
                             for n in state.integer.names])
    measured = []
    forwards = 2
    # Measure each large pool once; each smaller condition is its prefix.
    for name, generation_field in proposals.items():
        pool = pool_for(name, generation_field, base, max(plan["pool_sizes"]), np.random.default_rng(seed), seen,
                        plan["proposal_axes"])
        truth = np.array([evaluate(state, source, task, cand)[0] - anchor for cand in pool])
        held = np.array([evaluate(state, transfer, task, cand)[0] - other for cand in pool])
        estimates = {method: np.array([f.predict_delta(base, *cand) for cand in pool]) for method,f in fitted.items()}
        forwards += 2 * len(pool)
        for size in plan["pool_sizes"]:
            a = truth[:size, 0]
            b = held[:size, 0]
            valid = a < -plan["epsilon"]
            row = {"pool": name, "size": size, "improved": float(np.mean(valid)), "best_delta": float(a.min()),
                   "best_transfer": float(b[np.argmin(a)]),
                   "improvement_transfer": float(np.mean(b[valid] < -plan["epsilon"])) if valid.any() else None,
                   "l0": float(np.mean([len(idx) for idx,q in pool[:size]])),
                   "l2": float(np.mean([np.linalg.norm((q-base[idx])*scaler[idx]) for idx,q in pool[:size]])),
                   "predictions": {}}
            for method, score in estimates.items():
                pred = score[:size]
                stats = metrics(pred, a)
                denom = float(np.abs(a).mean())
                selected = {}
                for policy in ("minimum", "gibbs", "uniform"):
                    queries = choose(pred, plan["query_budget"], policy, np.random.default_rng(seed+1))
                    best = queries[np.argmin(a[queries])]
                    selected[policy] = {"queries": queries.tolist(), "delta": float(a[best]), "transfer": float(b[best]),
                                        "regret": float(a[best]-a.min())}
                row["predictions"][method] = {**stats,"relative_mae": stats["mae"]/max(denom, plan["epsilon"]),
                                              "selection": selected}
            if task in ("D3", "D4"):
                row["conditional_at_best_nll"] = float(truth[np.argmin(a),3])
                row["mass_nll_at_best_nll"] = float(truth[np.argmin(a),4])
            measured.append(row)
        yield measured[-len(plan["pool_sizes"]):], {
            "pool": name, "moves": [[a.tolist(),q.tolist()] for a,q in pool],
            "source_delta": truth.tolist(), "transfer_delta": held.tolist(),
            "predictions": {k:v.tolist() for k,v in estimates.items()}, "pool_forwards": 2 * len(pool)}
    yield None, {"oracle_forwards": forwards}


def interactions(state, batch, task, rng, count):
    ends = state.integer.ends
    start = np.r_[0,ends[:-1]]
    groups = [np.arange(a,b) for a,b in zip(start,ends,strict=True)]
    anchor, _ = evaluate(state, batch, task)
    base = state.current.astype(np.int8)
    rows = []
    for _ in range(count):
        groups_selected = rng.choice(len(groups), 2, replace=False)
        changes = []
        for group in groups_selected:
            indices = groups[group]
            local, codes = move(base[indices], rng, min(32,len(indices)))
            changes.append((indices[local],codes))
        together = tuple(np.concatenate(components) for components in zip(*changes,strict=True))
        values = [evaluate(state,batch,task,cand)[0] - anchor for cand in (*changes,together)]
        rows.append({"groups": [state.integer.names[g] for g in groups_selected], "single": [x.tolist() for x in values[:2]],
                     "joint": values[2].tolist(), "interaction": (values[2]-values[0]-values[1]).tolist()})
    return rows, 1 + 3*count


def closed_loop(initial, codes, scales, learning, rows, validation, task, plan, seed):
    results = {}
    for method in ("group-legacy","group-composed"):
        field_rng=np.random.default_rng([seed,521])
        rng_batches=np.random.default_rng([seed,522])
        rng_choice=np.random.default_rng([seed,523])
        integer = IntegerState(copy.deepcopy(initial),codes,scales,learning["int4_bounds"])
        state = legacy.MutableCodes(integer)
        model = GroupedSurface(len(state.current))
        saved = []
        for step in range(plan["closed_steps"]):
            batch_idx = rng_batches.choice(len(rows),learning["batch_size"],replace=False)
            batch = rows[batch_idx]
            baseline, weights = evaluate(state,batch,task)
            model.weights = weights
            base = state.current.astype(np.int8)
            pool = pool_for(method,model,base,plan["pool_sizes"][0],field_rng,(),plan["proposal_axes"])
            score = np.array([model.predict_delta(base, *cand) for cand in pool])
            chosen = choose(score,plan["query_budget"],"gibbs",rng_choice)
            candidates = []
            for index in chosen:
                axes, codes_after = pool[index]
                value, _ = evaluate(state,batch,task,(axes,codes_after))
                delta = value-baseline
                model.observe(base,axes,codes_after,delta[1:3],group=True)
                candidates.append((axes,codes_after,delta))
            best = min(candidates,key=lambda candidate: candidate[2][0])
            if best[2][0]<0:
                state.set(best[0],best[1],accepted=True)
            model.changed_rows.clear()
            saved.append({"batch":batch_idx.tolist(),"proposal_l0":float(np.mean([len(a) for a,c in pool])),
                          "accepted":bool(best[2][0]<0),"best_delta":best[2].tolist(),
                          "queried":[[a.tolist(),q.tolist(),delta.tolist()] for a,q,delta in candidates]})
        score = legacy.old.metrics(integer.model, validation, learning["batch_size"])
        results[method]={"steps":saved,"validation":score,"train_forwards":len(saved)*(plan["query_budget"]+1)}
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--drive-root",type=Path,required=True)
    parser.add_argument("--output-root",type=Path,default=ROOT/"runs")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--seeds",nargs="+",type=int)
    parser.add_argument("--tasks",nargs="+",choices=["D1","D2","D3","D4"])
    args=parser.parse_args()
    plan=json.loads((ROOT/"configs/experiments/E520.json").read_text())
    learning=json.loads((ROOT/"configs/experiments/E501.json").read_text())
    ref=json.loads((ROOT/learning["reference_config"]).read_text())
    seeds=args.seeds or ([plan["pilot_seed"]] if args.smoke or args.pilot else plan["seeds"])
    tasks=args.tasks or (["D3"] if args.smoke else list(plan["archives"]))
    if args.smoke:
        plan.update(steps=[0,512,2048],pool_sizes=[8],fit_observations=8,interaction_pairs=1,closed_steps=2)
    if args.pilot:
        plan.update(steps=[0,512],pool_sizes=[32],closed_steps=16)
    torch.set_num_threads(ref["cpu_threads"])
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    scales=legacy.old.DiscreteWeights(legacy.old.Decoder(**ref["model"]),*learning["int4_bounds"]).scales
    now=datetime.now(timezone.utc)
    out=args.output_root/"E520"/f"{now:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    out.mkdir(parents=True)
    write_json(out/"config.json",{"plan":plan,"reference":ref,"learning":learning,"seeds":seeds,"tasks":tasks})
    meta={"status":"running","commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
          "started_at":now.isoformat(),"torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform(),
          "device":"cpu"}
    write_json(out/"metadata.json",meta)
    verified=set()
    report=[]
    try:
        for task,seed in itertools.product(tasks,seeds):
            checkpoint_seed=plan["pilot_checkpoint_seed"] if args.smoke or args.pilot else seed
            torch.manual_seed(checkpoint_seed)
            initial=legacy.old.Decoder(**ref["model"])
            if task in ("D3","D4"):
                saved=generate(task,ref["data"],ref["model"]["context"],plan["context_seed"])
                data={k:torch.from_numpy(a) for k,(a,_) in saved.items()}
            else:
                data=datasets_for(task,learning,ref)
            eid,name,digest,method=plan["archives"][task]
            path=args.drive_root/"runs"/eid/name
            if path not in verified:
                if archive_digest(path)!=digest:
                    raise ValueError("Phase 7 archive checksum mismatch")
                verified.add(path)
            with zipfile.ZipFile(path) as archive:
                checkpoints,provenance=checkpoint_states(archive,task,checkpoint_seed,method,initial,scales,learning,ref,plan["steps"])
            for step,codes in checkpoints.items():
                case=out/f"{task}-s{seed}-step{step}"
                case.mkdir()
                integer=IntegerState(copy.deepcopy(initial),codes,scales,learning["int4_bounds"])
                state=legacy.MutableCodes(integer)
                rng_seed=[seed,step,int(task[-1])]
                rng=np.random.default_rng(rng_seed)
                per_batch=learning["batch_size"]
                # Independent diagnostic batches, sampled as disjoint rows of the training split.
                vectors=rng.choice(len(data["train"]),3*per_batch,replace=False).reshape(3,per_batch)
                fitting,source,transfer=[data["train"][idx] for idx in vectors]
                fitted,seen,fit_forwards=fit_fields(state,fitting,task,plan["fit_observations"],rng,plan)
                torch.save(codes,case/"checkpoint.pt")
                details=[]
                logged=[]
                for panel, logs in oracle_panels(state,source,transfer,task,fitted,seen,plan,rng.integers(2**32)):
                    if panel is not None:
                        details.extend(panel)
                    logged.append(logs)
                inter, inter_forwards=interactions(state,source,task,rng,plan["interaction_pairs"])
                row={"task":task,"seed":seed,"checkpoint_seed":checkpoint_seed,"step":step,"source":provenance,
                     "batch_indices":vectors.tolist(),"fit_forwards":fit_forwards,
                     "oracle_forwards":logged[-1]["oracle_forwards"],"interaction_forwards":inter_forwards,
                     "interactions":inter,"pools":details}
                if task in ("D3","D4") and step==512:
                    row["closed_loop"]=closed_loop(initial,codes,scales,learning,data["train"],data["validation"],task,plan,seed)
                write_json(case/"observations.json",{"fits":[[list(k),v] for k,v in seen.items()],"pools":logged})
                report.append(row)
                write_json(out/"summary.json",report)
                print(f"Completed {task} {seed} {step}",flush=True)
        meta["status"]="completed"
    except BaseException as err:
        meta.update(status="failed",error=repr(err))
        raise
    finally:
        meta.update(ended_at=datetime.now(timezone.utc).isoformat(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        write_json(out/"metadata.json",meta)
    print(out.resolve())


if __name__=="__main__":
    main()
