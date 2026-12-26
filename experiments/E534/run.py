from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import main
from lowbit_learning.direct_feedback import MatrixFeedback
from lowbit_learning.field_learning import FieldLearning


METHODS = {"A-accumulate": FieldLearning, "A-reset": FieldLearning, "C-matrix": MatrixFeedback}

if __name__ == "__main__":
    main("E534", METHODS)
