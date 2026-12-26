from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import main
from lowbit_learning.target_learning import Targets

METHODS = {key: Targets for key in ("B-identity", "B-lowrank", "B-shuffle")}

if __name__ == "__main__":
    main("E535", METHODS)
