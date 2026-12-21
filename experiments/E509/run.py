"""E509 fixed widths, width replacement, and residual components."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.E508.run import main, surface_for
from landscape.multiscale_surface import MultiScaleSurface


def surface(method, axes, settings):
    if method == "rbf":
        return surface_for(method, axes, settings)
    normalized = method.endswith("_norm")
    kind = method.removesuffix("_norm")
    width = float(kind.removeprefix("fixed")) if kind.startswith("fixed") else (2. if kind == "narrow_wide" else 24.)
    model = MultiScaleSurface(axes, width, settings["rate"], settings["damping"], normalized=normalized)
    if kind == "mixed":
        model.extend(8.)
        model.extend(2.)
    return model


def schedule(model, method, step, limit):
    kind = method.removesuffix("_norm")
    if not kind.startswith("staged") and kind not in {"wide_narrow", "narrow_wide"}:
        return None
    thresholds = {limit//4+1: 1, limit//2+1: 2}
    stage = thresholds.get(step)
    if stage is None:
        return None
    if kind.startswith("staged"):
        model.extend((24.,8.,2.)[stage])
        if kind == "staged_slow":
            model.gains[0] = 0.25
            model.adjust_damping()
        return {"operation": "add", "widths": model.widths.copy(), "gains": model.gains.copy()}
    widths = (24., 8., 2.) if kind == "wide_narrow" else (2., 8., 24.)
    model.change_width(widths[stage])
    return {"operation": "refit", "widths": model.widths.copy(), "observations_replayed": len(model.history)}


if __name__ == "__main__":
    main("E509", factory=surface, schedule=schedule)
