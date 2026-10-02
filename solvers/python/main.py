"""Run the supplied IO/evaluation code. Your algorithm belongs in solver.py."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from maintenance_test.python_runner import main
from solver import solve

if __name__ == "__main__":
    # Provided workflow: load OMMX Instance -> call YOUR solve() -> evaluate State
    # into a Solution -> save and print. Step-by-step comments are in python_runner.py.
    main(solve)
