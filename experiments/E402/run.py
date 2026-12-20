import argparse
import io
import json
import os
import platform
import resource
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from landscape.interactions import contrast_basis, rank1_pairs
from landscape.panels import sha256, write_json
from landscape.reconstruction import compare_reconstructions, fit_columns


def methods_for(config, basis, terms):
    ridges = [(r,) for r in config["ridges"]]
    orders = np.array([len(axes) for axes in terms])
    def regression(degree):
        features = basis[:, orders <= degree]
        return lambda obs, vals, p: fit_columns(features, obs, vals, p[0])

    second = basis[:, orders <= 2]
    second_terms = [term for term in terms if len(term) <= 2]
    return {
        "additive": (ridges, regression(1)), "pairs": (ridges, regression(2)),
        "rank1_pairs": (ridges, lambda obs, vals, p: rank1_pairs(second, second_terms, obs, vals, p[0])),
        "through_3": (ridges, regression(3)), "through_4": (ridges, regression(4)),
    }


def diagnostics(surfaces, config, panels, basis, terms):
    orders = np.array([len(axes) for axes in terms])
    records = {}
    for key, grid in surfaces.items():
        seed = int(key.split("_", 1)[0][1:])
        if seed not in config["evaluation_seeds"]:
            continue
        centered = grid.ravel() - grid.mean()
        coefficients = basis.T @ centered
        energy = np.square(coefficients)
        scale = np.linalg.norm(centered)
        reconstruction = basis @ coefficients
        if not np.allclose(centered, reconstruction, rtol=0, atol=1e-12):
            raise RuntimeError("Complete contrast basis lost variance")
        panel = panels[key]
        reference = panel["states"][-1].index(panel["anchors"][-1])
        context = grid[..., reference].ravel()
        residuals = []
        for other in range(grid.shape[-1]):
            if other != reference:
                target = grid[..., other].ravel()
                difference = (target - target.mean()) - (context - context.mean())
                residuals.append(float(np.sqrt(np.mean(difference ** 2)) / (scale / np.sqrt(grid.size))) if scale else None)
        numerator = [float(energy[orders == i].sum()) for i in range(1, 5)]
        denominator = float(energy.sum())
        records[key] = {
            "order_energy_fractions": [x / denominator if denominator else None for x in numerator],
            "context_shift_nrmse": residuals,
        }
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--surfaces", type=Path, required=True)
    parser.add_argument("--panel-setup", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    raw_config = (ROOT / "configs/experiments/E402.json").read_bytes()
    config = json.loads(raw_config)
    raw, panel_raw = args.surfaces.read_bytes(), args.panel_setup.read_bytes()
    if sha256(raw) != config["surface_sha256"] or sha256(panel_raw) != config["panel_setup_sha256"]:
        parser.error("E401 input SHA-256 mismatch")
    with np.load(io.BytesIO(raw)) as archive:
        surfaces = {key: archive[key] for key in archive.files}
    panel_setup = json.loads(panel_raw)
    if len(surfaces) != 24 or any(x.shape != (3,)*4 or not np.isfinite(x).all() for x in surfaces.values()):
        raise ValueError("Expected 24 complete finite E401 4D surfaces")
    if args.smoke:
        surfaces = {key: value for key, value in surfaces.items() if key in ("s0_qk_l0_d1", "s1_qk_l0_d1")}
        config.update(budgets=[8], tuning_masks=[40211], evaluation_masks=[40221], ridges=[0.0001])
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%SZ}_seed{config['evaluation_masks'][0]}_{uuid.uuid4().hex[:8]}"
    output = args.output_root / "E402" / run_id
    output.mkdir(parents=True)
    meta = {"run_id": run_id, "status": "running", "smoke": args.smoke, "started_at": now.isoformat(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "config_sha256": sha256(raw_config), "source_run": config["surface_run"],
            "source_surface_sha256": sha256(raw), "source_panel_sha256": sha256(panel_raw),
            "device": "cpu", "python": platform.python_version(), "numpy": np.__version__,
            "openblas_threads": os.getenv("OPENBLAS_NUM_THREADS")}
    write_json(output / "metadata.json", meta)
    start = perf_counter()
    try:
        basis, terms = contrast_basis(4)
        result = compare_reconstructions(config, surfaces, output, methods_for(config, basis, terms))
        audit = diagnostics(surfaces, config, panel_setup["panels"], basis, terms)
        write_json(output / "interaction-diagnostics.json", audit)
        fractions = np.asarray([r["order_energy_fractions"] for r in audit.values()], dtype=float)
        context = np.asarray([r["context_shift_nrmse"] for r in audit.values()], dtype=float)
        write_json(output / "summary.json", {
            **result, "mean_order_energy_fractions": np.nanmean(fractions, axis=0).tolist(),
            "maximum_high_order_energy_fraction": float(np.nanmax(np.sum(fractions[:, 2:], axis=1))),
            "median_context_shift_nrmse": float(np.nanmedian(context)),
            "maximum_context_shift_nrmse": float(np.nanmax(context)),
            "transformer_forward_calls": 0, "elapsed_seconds": perf_counter() - start,
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        })
        meta["status"] = "completed"
    except BaseException as error:
        meta.update(status="failed", error=repr(error))
        raise
    finally:
        meta["ended_at"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "metadata.json", meta)
    print(output.resolve())


if __name__ == "__main__":
    main()
