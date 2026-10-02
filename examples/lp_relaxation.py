"""Solve just the root LP relaxation of an Artifact; this is NOT branch-and-bound."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from maintenance_test.artifacts import load_instance
from maintenance_test.lp import LpRelaxation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("artifact", type=Path)
parser.add_argument("--time-limit", type=float, default=5)
args = parser.parse_args()
# Load the original OMMX Instance. The helper relaxes integrality, preserving the equations.
lp = LpRelaxation(load_instance(args.artifact))
result = lp.solve({}, args.time_limit)
print("LP status:", result.status)
print("LP objective (only available at optimality):", result.objective)
if result.status == "optimal":
    print("Fractional variables:", sum(abs(v - round(v)) > 1e-6 for v in result.values.values()))
    print("First variable values (original IDs):", list(result.values.items())[:5])
print("This is an LP result; it is not an integer-feasibility or MIP-optimality claim.")
