import json
import tempfile
import unittest
from pathlib import Path

from experiments.E531.gate import PRIOR, decide


class Phase9GateTests(unittest.TestCase):
    def test_nll_and_long_distance_thresholds_use_independent_references(self):
        settings = {
            "datasets": ["D1", "D3", "D4"],
            "seeds": [0, 1, 2],
            "confirm_forwards": 2520,
            "min_relative_validation_nll_gain": .05,
            "min_distance_accuracy_gain": .05,
            "min_agreeing_seeds": 2,
        }
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            rows = []
            for task in settings["datasets"]:
                for seed in settings["seeds"]:
                    for method in (*PRIOR, "direction-4"):
                        nll = .90 if method == "direction-4" else 1. if method == "legacy-orthogonal" else 1.1
                        if method == "direction-4":
                            accuracy = .36 if task == "D3" else .33
                        else:
                            accuracy = .30 if method == "legacy-joint" else .21
                        result = {"nll": nll, "forwards": 2520, "context": {"distance_ge_4": {"accuracy": accuracy}}}
                        rows.append({"dataset": task, "seed": seed, "method": method, "validation": [result]})
                        if task != "D1":
                            dest = directory / task / f"seed-{seed}" / method
                            dest.mkdir(parents=True)
                            (dest / "short-validation.json").write_text(
                                json.dumps({"4": {"distance_ge_4": {"accuracy": .29}}}))
            (directory / "summary.json").write_text(json.dumps({"test_evaluated": False, "results": rows}))
            decisions = decide([directory], settings)["results"]
            self.assertEqual(decisions["D1"]["extend"], "direction-4")
            self.assertEqual(decisions["D3"]["extend"], "direction-4")
            self.assertEqual(decisions["D4"]["nll_reference"], "legacy-orthogonal")
            self.assertEqual(decisions["D4"]["distance_reference"], "legacy-joint")
            self.assertIsNone(decisions["D4"]["extend"])
