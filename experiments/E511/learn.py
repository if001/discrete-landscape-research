"""Live comparison only after E511's reserved-state evidence."""

import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.E508.run import main,surface_for
from landscape.pair_surface import PairSurface


def make(method,axes,settings):
    if method in {"centered_pair","existing_pair"}:
        return PairSurface(axes,settings["width"],settings["rate"],settings["damping"],settings["pair_weight"],
                           centered=method=="centered_pair")
    return surface_for(method,axes,settings)


if __name__=="__main__":
    main("E511",factory=make)
