"""Optional HiGHS comparison, kept outside the artifact-generation notebook."""
import argparse
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import highspy
from ommx.v1 import State
from ommx_highs_adapter import OMMXHighsAdapter
from maintenance_test.artifacts import load_instance, save_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--route", choices=["adapter", "mps"], default="adapter")
    parser.add_argument("--time-limit", type=float, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.artifact.resolve():
        parser.error("Output must differ from input")
    instance = load_instance(args.artifact)
    if args.route == "adapter":
        adapter = OMMXHighsAdapter(instance)
        highs = adapter.solver_input
        # Adapter construction can initialize HiGHS's global scheduler with its
        # default thread count. Reset it before this single-threaded experiment.
        highs.resetGlobalScheduler(True)
    else:
        highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    for name, value in {"threads": 1, "random_seed": 0, "time_limit": args.time_limit}.items():
        if highs.setOptionValue(name, value) != highspy.HighsStatus.kOk:
            raise ValueError(f"Invalid HiGHS option: {name}")
    if args.route == "mps":
        with tempfile.TemporaryDirectory(prefix="maintenance-mps-") as directory:
            path = Path(directory) / "model.mps.gz"
            instance.save_mps(str(path))
            if highs.readModel(str(path)) != highspy.HighsStatus.kOk:
                raise RuntimeError("HiGHS could not load MPS")
    if highs.run() == highspy.HighsStatus.kError:
        raise RuntimeError("HiGHS failed to execute")
    print(highs.modelStatusToString(highs.getModelStatus()))
    if highs.getInfo().primal_solution_status != highspy.SolutionStatus.kSolutionStatusFeasible:
        print("No feasible incumbent found within the budget; no Solution is saved.")
        return
    if args.route == "adapter":
        state = adapter.decode(highs).raw.state
    else:
        entries = {}
        for column, value in enumerate(highs.getSolution().col_value):
            status, name = highs.getColName(column)
            if status != highspy.HighsStatus.kOk or not name.startswith("OMMX_VAR_"):
                raise RuntimeError("Unexpected MPS variable name")
            entries[int(name.removeprefix("OMMX_VAR_"))] = value
        state = State(entries=entries)
    solution = save_result(args.output, instance, state, f"HiGHS/{args.route}")
    print({"feasible": solution.feasible, "objective": solution.objective})


if __name__ == "__main__":
    main()
