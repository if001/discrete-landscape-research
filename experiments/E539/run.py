from pathlib import Path
import importlib
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.E533.run import main


def methods(selected):
    return {name: implementation for experiment in selected
            for name, implementation in importlib.import_module(f"experiments.{experiment}.run").METHODS.items()}


if __name__ == "__main__":
    selected = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1].startswith("E5") else []
    if selected:
        sys.argv.pop(1)
    main("E539", methods(selected))
