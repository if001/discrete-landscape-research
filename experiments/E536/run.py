from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import main
from lowbit_learning.direct_feedback import BlockFeedback, MatrixFeedback


METHODS = {key: BlockFeedback for key in ("C-block", "C-dense", "C-shuffle", "C-counter")}
METHODS["C-matrix"] = MatrixFeedback

if __name__ == "__main__":
    main("E536", METHODS)
