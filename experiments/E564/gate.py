"""Decide follow-up using paired validation at exactly the E564 token budgets."""

def judge(candidate, int4, adamw, gate):
    start = candidate[0]["nll"] - adamw[0]["nll"]
    end = candidate[1]["nll"] - adamw[1]["nll"]
    baseline = int4[1]["nll"] - adamw[1]["nll"]
    return {"ppl_ratio": candidate[1]["ppl"] / adamw[1]["ppl"], "early_nll_gap": start, "late_nll_gap": end,
            "nll_gap_reduction": 1 - end / baseline if baseline > 0 else None,
            "quality_improved_vs_int4": candidate[1]["nll"] < int4[1]["nll"]}


def decision(rows, gate):
    if all(r["stable"] and r["ppl_ratio"] <= gate["support_ppl_ratio"] for r in rows):
        return "support"
    if all(r["ppl_ratio"] <= gate["continue_ppl_ratio"] and r["late_nll_gap"] < r["early_nll_gap"] for r in rows):
        return "short-scale"
    if all(r["ppl_ratio"] <= gate["scale_ppl_ratio"] and r["nll_gap_reduction"] is not None
           and r["nll_gap_reduction"] >= gate["required_gap_reduction"]
           and r["late_nll_gap"] <= r["early_nll_gap"] for r in rows):
        return "short-scale"
    if all(r["quality_improved_vs_int4"] for r in rows):
        return "improved-below-gate"
    return "unconfirmed"
