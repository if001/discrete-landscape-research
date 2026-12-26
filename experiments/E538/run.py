from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import main
from lowbit_learning.local_learning import LocalCE

METHODS = {"E-local": LocalCE}

if __name__ == "__main__":
    main("E538", METHODS)
