"""Confirm the one eligible finite rule on an independent seed and at longer budgets."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path

from experiments.E551.run import read
from experiments.E562.train import ROOT
from experiments.E575.run import QATLearner
from experiments.E580.run import aligned, launch_case, record
from lowbit_learning.lm.finite_learner import FiniteStateLearner
from lowbit_learning.lm.phase19 import MatchedDiscreteLearner
from lowbit_learning.lm.runner import write_json


def recase(args, source, original, arm, seed, steps, *, reference=None, reset_switch=None):
    identity = original["config"]["training_identity"]
    cfg = deepcopy(original["config"]["config"])
    cfg["phase19"].update(execution="E583", quantity=steps, seed=seed)
    cfg["budget"].update(main_updates=steps,
                         main_tokens=steps * identity["batch"] * identity["model"]["context"] + 1)
    if steps > 2607:
        cfg["train"].update(single_data_pass=True,
                            validation_tokens=[1000000,2000000,4000000,8000000,16000000,24000000,32000000,40000000])
    else:
        cfg["train"]["validation_tokens"] = [1000000,2000000,4000000,8000000,16000000]
    if reset_switch is not None:
        cfg["train"]["matrix_width_switch"] = reset_switch
    train = cfg["train"]
    method, rate = identity["method"], identity["rate"]
    if arm == "candidate":
        factory = partial(FiniteStateLearner, rule=cfg["phase19"]["finite_rule"],
                          vector_rate=.0003 if cfg["phase19"]["vector"] == "B" else None,
                          warmup=train["warmup_updates"])
    elif arm == "reference":
        factory = partial(MatchedDiscreteLearner, vector_rate=cfg["phase19"].get("vector_rate"),
                          warmup=train["warmup_updates"])
    elif method == "R1":
        factory = QATLearner
    else:
        factory = partial(MatchedDiscreteLearner, vector_rate=.0003, master_group="matrix",
                          warmup=train["warmup_updates"])
    resume = Path(reference["done"]["final_checkpoint"]) if reference else None
    folder = launch_case(args, "E583", source, cfg, method, seed, rate, factory, initial_resume=resume)
    output = record(folder)
    if output["done"]["step"] != steps:
        raise ValueError("The confirmation did not stop at the requested effective-batch boundary")
    return output


def end_nll(row):
    return row["done"]["curve"][-1]["nll"]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--drive", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--selection", type=Path, required=True)
    cli.add_argument("--diagnosis", type=Path, required=True)
    args = cli.parse_args()
    args.stage, args.device = "main", "cuda"
    plan = read(ROOT / "configs/experiments/E583.json")
    selection = read(args.selection)
    candidate = selection["selected"]
    result = {"selected": candidate, "eight_million_confirmed": False, "long_gate": False}
    if not candidate:
        write_json(args.output, result | {"finished": True, "reason": "No E582 candidate met the 8M criteria"})
        return

    diagnoses = read(args.diagnosis)
    q = diagnoses["rows"]["R"]
    diagnostic_base = read(ROOT / "configs/experiments/E562.json")
    seed = plan["independent_seed"]
    ref = selection["rows"]["R0"]
    sel = selection["rows"][candidate]
    independent = {arm: recase(args, diagnostic_base, original, arm, seed, plan["short_updates"])
                   for arm, original in (("reference", ref), ("candidate", sel))}
    aligned(list(independent.values()))
    seed_gain = end_nll(independent["reference"]) - end_nll(independent["candidate"])
    gain_min = plan["minimum_nll_gain"]
    both = min(seed_gain, selection["gains"][candidate]) >= gain_min
    result.update(independent=independent, independent_gain=seed_gain, eight_million_confirmed=both)
    write_json(args.output, result)
    if both:
        switch = {"start_tokens": plan["switch_tokens"], "new_width": 4, "new_strength": .2,
                  "reset_counter": True}
        seed = plan["seed"]
        originals = {"reference": ref, "candidate": sel, "qat": q}
        continuation = {arm: recase(args, diagnostic_base, original, arm, seed, plan["confirmation_updates"],
                                    reference=original, reset_switch=switch if arm != "qat" else None)
                        for arm, original in originals.items()}
        aligned(list(continuation.values()))
        base, candidate_nll, qat = (end_nll(continuation[arm]) for arm in ("reference", "candidate", "qat"))
        base_gap = base - qat
        gap = candidate_nll - qat
        q_close = gap <= plan["qat_nll_window"] or (base_gap > 0 and gap <= base_gap * (
            1 - plan["qat_gap_fraction_reduction"]))
        memory = lambda row: row["progress"]["training_memory_peaks"]["peak_allocated_bytes"]
        better_memory = memory(continuation["candidate"]) < memory(continuation["qat"])
        long_ok = base - candidate_nll >= gain_min and q_close and better_memory
        result.update(confirmation=continuation, confirmation_gain=base-candidate_nll,
                      qat_gap=gap, original_qat_gap=base_gap, long_gate=long_ok,
                      confirmation_memory_lower_than_qat=better_memory)
        write_json(args.output, result)
        if long_ok:
            long = {arm: recase(args, diagnostic_base, originals[arm], arm, seed, plan["long_updates"],
                               reference=continuation[arm], reset_switch=switch) for arm in ("reference","candidate")}
            aligned(list(long.values()))
            historical = read(ROOT / "reports/E577/metrics.json")
            result.update(long=long, long_gain=end_nll(long["reference"])-end_nll(long["candidate"]),
                          historical_same_compute={k: v["done"]["curve"][-1] for k, v in historical.items()})
    result["finished"] = True
    write_json(args.output, result)


if __name__ == "__main__":
    main()
