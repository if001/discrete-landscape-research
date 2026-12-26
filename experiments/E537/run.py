from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import main
from lowbit_learning.direct_feedback import BlockFeedback, MatrixFeedback


class MatrixCounter(MatrixFeedback):
    def update(self, gradients, rows):
        self.codes.apply(gradients, self.rate, mode="counter")


METHODS = {"C-block": BlockFeedback, "C-counter": BlockFeedback,
           "C-matrix": MatrixFeedback, "C-matrix-counter": MatrixCounter}

if __name__ == "__main__":
    main("E537", METHODS)
