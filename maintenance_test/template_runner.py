"""Python OMMX IO bridge for the C++ template only."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time

from maintenance_test.artifacts import checked_state, load_instance, save_result, write_linear_model
from maintenance_test.display import print_model, print_result

CANDIDATE = Path(__file__).resolve().parents[1]


def no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def main(default_solver: Path | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--solver", type=Path, default=default_solver or CANDIDATE / "solvers/cpp/maintenance-starter")
    parser.add_argument("--output", type=Path, required=True, help="Result OMMX Artifact (.ommx)")
    parser.add_argument("--time-limit", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--io-grace", type=float, default=60.0, help="Additional worker wall seconds for parsing and output")
    args = parser.parse_args()
    if not math.isfinite(args.time_limit) or args.time_limit <= 0 or not math.isfinite(args.io_grace) or args.io_grace < 0:
        parser.error("Time limit must be positive and IO grace nonnegative, both finite")
    if not 0 <= args.seed < 2**64:
        parser.error("Seed must be an unsigned 64-bit integer")
    if args.output.suffix != ".ommx" or args.output.resolve() == args.artifact.resolve():
        parser.error("Output must be a different .ommx file from the input")

    start = time.perf_counter()
    # STEP 1: Load the OMMX Artifact and extract the original optimization Instance.
    instance = load_instance(args.artifact)
    print_model(instance, args.artifact.name)
    solver = args.solver.resolve()
    with tempfile.TemporaryDirectory(prefix="maintenance-template-") as temporary:
        model_path = Path(temporary) / "model.txt"
        # Pass all original linear equations to C++; candidates do not edit this transport.
        write_linear_model(instance, model_path)
        command = [str(solver), "--worker", str(model_path)]
        command += ["--time-limit", str(args.time_limit), "--seed", str(args.seed)]
        worker_start = time.perf_counter()
        # STEP 2: The worker runs YOUR algorithm in solvers/cpp/solver.hpp::solve().
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, start_new_session=True)
        try:
            stdout, stderr = process.communicate(timeout=args.time_limit + args.io_grace)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            raise RuntimeError("Worker exceeded its wall-clock guard; no solution was evaluated") from None
        worker_wall = time.perf_counter() - worker_start
    if stderr:
        print(stderr, file=sys.stderr, end="")
    if process.returncode:
        raise RuntimeError(f"Worker exited with code {process.returncode}")
    payload = json.loads(stdout, object_pairs_hook=no_duplicate_keys)
    # STEP 3: Convert the values returned by C++ into an OMMX State (ID -> value).
    state = checked_state(instance, payload["entries"])
    # STEP 4: Evaluate State -> Solution with OMMX, then save both.
    # save_result checks domains/constraints, computes the objective and writes the Artifact.
    solution = save_result(args.output, instance, state, solver.name)
    failed = [c for c in solution.raw.constraints if not c.feasible]
    summary = {
        "input_artifact": args.artifact.name,
        "input_sha256": hashlib.sha256(args.artifact.read_bytes()).hexdigest(),
        "solver": solver.name,
        "status": "feasible" if solution.feasible else "no_feasible_solution",
        "feasible": solution.feasible,
        "objective": solution.objective,
        "violated_constraints": len(failed),
        "violation_examples": [{"id": c.id, "name": c.name, "subscripts": c.subscripts,
                                "value": c.evaluated_value} for c in failed[:5]],
        "seed": args.seed,
        "time_limit_seconds": args.time_limit,
        "worker_wall_seconds": worker_wall,
        "end_to_end_seconds": time.perf_counter() - start,
        "worker_peak_rss_mib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024),
        "runner_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024),
        "result_artifact": args.output.name,
        "state_file": args.output.with_suffix(".state.pb").name,
    }
    args.output.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    # STEP 5: Print the evaluated result; stdout also provides the machine-readable summary.
    print_result(summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
