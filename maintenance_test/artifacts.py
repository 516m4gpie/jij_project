"""Provided OMMX IO for the notebook, Python template and C++ bridge."""
from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path
import tempfile

from ommx.artifact import Artifact, ArtifactBuilder
from ommx.v1 import Instance, State

INSTANCE_MEDIA_TYPE = "application/org.ommx.v1.instance"
SOLUTION_MEDIA_TYPE = "application/org.ommx.v1.solution"


@contextmanager
def archive_builder(path: Path):
    """Replace an output atomically; OMMX itself requires a new archive path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".ommx-build-", dir=path.parent) as directory:
        temporary = Path(directory) / "artifact.ommx"
        builder = ArtifactBuilder.new_archive_unnamed(temporary)
        yield builder
        builder.build()
        temporary.replace(path)


def save_instance(path: Path, instance: Instance, parameters: dict) -> None:
    """Keep the original algebra and business parameters together, without solutions."""
    with archive_builder(path) as builder:
        builder.add_instance(instance)
        builder.add_json(parameters, title="business_parameters")


def load_instance(path: Path) -> Instance:
    # Load the archive, locate the Instance layer, and deserialize the optimization model.
    artifact = Artifact.load_archive(path)
    layers = [layer for layer in artifact.layers if layer.media_type == INSTANCE_MEDIA_TYPE]
    if len(layers) != 1:
        raise ValueError("Expected exactly one OMMX Instance layer")
    return artifact.get_instance(layers[0])


def checked_state(instance: Instance, entries: dict) -> State:
    """Require an explicit, finite value for every original variable ID."""
    expected = {variable.id for variable in instance.raw.decision_variables}
    normalized = {}
    for key, value in entries.items():
        if isinstance(key, bool) or not isinstance(key, (int, str)):
            raise ValueError("State keys must be variable IDs")
        variable_id = int(key)
        if variable_id in normalized:
            raise ValueError("Duplicate variable ID")
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ValueError("State values must be finite numbers")
        normalized[variable_id] = float(value)
    actual = set(normalized)
    if actual != expected:
        raise ValueError(f"State ID mismatch: {len(expected - actual)} missing, {len(actual - expected)} unknown")
    return State(entries=normalized)


def save_result(path: Path, instance: Instance, state: State, solver: str):
    """Evaluate the State with OMMX and save the resulting Solution and its Instance."""
    state = checked_state(instance, state.entries)
    # Convert State -> Solution by evaluating the original objective and constraints.
    solution = instance.evaluate(state, atol=1e-6)
    with archive_builder(path) as builder:
        # Save the original Instance and the Solution that references it in one Artifact.
        descriptor = builder.add_instance(instance)
        solution.instance = descriptor.digest
        solution.solver = solver
        builder.add_solution(solution)
    Path(path).with_suffix(".state.pb").write_bytes(state.to_bytes())
    return solution


def write_linear_model(instance: Instance, path: Path) -> None:
    """Transport the complete original linear model to the SDK-free C++ worker.

    This is a temporary internal format, not an OMMX Artifact format. All IDs,
    variable bounds, names, subscripts and linear equations are retained.
    """
    raw = instance.raw
    if raw.removed_constraints:
        raise ValueError("The C++ template expects an untransformed model")
    variables, constraints = raw.decision_variables, raw.constraints
    with Path(path).open("w") as stream:
        def write(*tokens):
            stream.write(" ".join(map(str, tokens)) + "\n")

        def identity(item):
            return [item.id, (item.name or "").encode().hex() or "-", len(item.subscripts), *item.subscripts]

        def function(expression):
            if expression.degree() > 1:
                raise ValueError("The C++ template supports linear models only")
            terms = expression.linear_terms
            write(expression.constant_term, len(terms))
            for variable_id, coefficient in terms.items():
                write(variable_id, coefficient)

        write("OMMX_LINEAR_V1", int(raw.sense), len(variables), len(constraints))
        for variable in variables:
            if variable.substituted_value is not None:
                raise ValueError("The C++ template expects unsubstituted variables")
            write(*identity(variable), int(variable.kind), variable.bound.lower, variable.bound.upper)
        function(raw.objective)
        for constraint in constraints:
            write(*identity(constraint), int(constraint.equality))
            function(constraint.function)
