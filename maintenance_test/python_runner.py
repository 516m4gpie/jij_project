"""Provided Python SDK plumbing. Edit solvers/python/solver.py for the algorithm."""
from pathlib import Path
from contextlib import redirect_stdout
import argparse
import hashlib
import json
import math
import resource
import sys
import time

from ommx.artifact import Artifact
from maintenance_test.artifacts import archive_builder, checked_state, INSTANCE_MEDIA_TYPE
from maintenance_test.display import print_model, print_result



def main(solve):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time-limit", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not math.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("Time limit must be finite and positive")
    if not 0 <= args.seed < 2**64:
        parser.error("Seed must be an unsigned 64-bit integer")
    if args.output.suffix != ".ommx" or args.output.resolve() == args.artifact.resolve():
        parser.error("Output must be a different .ommx file from the input")

    start = time.perf_counter()
    # STEP 1: Load the OMMX Artifact and extract its original optimization Instance.
    # All variables, the objective and every named constraint reach solve() unchanged.
    artifact = Artifact.load_archive(args.artifact)
    layers = [layer for layer in artifact.layers if layer.media_type == INSTANCE_MEDIA_TYPE]
    if len(layers) != 1:
        raise ValueError("Expected exactly one OMMX Instance layer")
    instance = artifact.get_instance(layers[0])
    print_model(instance, args.artifact.name)

    # STEP 2: Run YOUR algorithm in solvers/python/solver.py::solve().
    # That function puts your assignment into an OMMX State (variable ID -> value).
    search_start = time.perf_counter()
    with redirect_stdout(sys.stderr):  # Normal print() in your algorithm remains visible.
        state = solve(instance, args.time_limit, args.seed)
    search_seconds = time.perf_counter() - search_start
    state = checked_state(instance, state.entries)
    # STEP 3: Evaluate your State to create an OMMX Solution.
    # OMMX computes the objective and checks bounds/integrality and every constraint.
    solution = instance.evaluate(state, atol=1e-6)

    # STEP 4: Save the Instance + evaluated Solution, and the State separately.
    # archive_builder uses the SDK ArtifactBuilder and atomically replaces outputs.
    with archive_builder(args.output) as builder:
        descriptor = builder.add_instance(instance)
        solution.instance = descriptor.digest
        solution.solver = "maintenance-template/python"
        builder.add_solution(solution)
    args.output.with_suffix(".state.pb").write_bytes(state.to_bytes())

    failed = [c for c in solution.raw.constraints if not c.feasible]
    summary = {
        "input_artifact": args.artifact.name,
        "input_sha256": hashlib.sha256(args.artifact.read_bytes()).hexdigest(),
        "solver": "maintenance-template/python", "ommx_sdk": "python",
        "status": "feasible" if solution.feasible else "no_feasible_solution",
        "feasible": solution.feasible, "objective": solution.objective,
        "violated_constraints": len(failed),
        "violation_examples": [{"id": c.id, "name": c.name, "subscripts": c.subscripts,
                                "value": c.evaluated_value} for c in failed[:5]],
        "seed": args.seed, "time_limit_seconds": args.time_limit,
        "search_seconds": search_seconds,
        "end_to_end_seconds": time.perf_counter() - start,
        "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024),
        "result_artifact": args.output.name,
        "state_file": args.output.with_suffix(".state.pb").name,
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    # STEP 5: Print the evaluated result; stdout also provides the machine-readable summary.
    print_result(summary)
    print(json.dumps(summary, indent=2, allow_nan=False))
