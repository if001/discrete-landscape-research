"""E510 controlled observation directions and axis/candidate budgets."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.E508.run import main, surface_for
from landscape.observation_policy import policy_step


def surface(method, axes, settings):
    return None if method.startswith("direct") else surface_for(
        method if method in {"fp32","qat"} else ("linear" if method.startswith("linear") else "rbf"), axes, settings
    )


if __name__ == "__main__":
    main("E510", factory=surface, stepper=policy_step)
