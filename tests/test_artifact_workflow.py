"""Artifact round trips, State validation and native template integration."""
import json
import os
from pathlib import Path
import subprocess
import sys

from ommx.artifact import Artifact
from ommx.v1 import DecisionVariable, Instance, State
import pytest

from maintenance_test.artifacts import (
    INSTANCE_MEDIA_TYPE, SOLUTION_MEDIA_TYPE, checked_state, load_instance,
    save_instance, save_result, write_linear_model,
)
from maintenance_test.template_runner import no_duplicate_keys

CANDIDATE = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def small():
    return load_instance(CANDIDATE / "artifacts/small_01.ommx")


def test_all_artifacts_have_original_variables_equations_and_no_solution():
    manifest = json.loads((CANDIDATE / "dataset_manifest.json").read_text())
    assert [e["name"] for e in manifest["instances"]] == [
        "small_01", "small_02", "medium_01", "medium_02", "large_01", "large_02",
    ]
    for entry in manifest["instances"]:
        assert entry["source_dataset"] == entry["name"]
        assert entry["artifact"] == f"artifacts/{entry['name']}.ommx"
        source = json.loads((CANDIDATE / entry["json"]).read_text())
        artifact = Artifact.load_archive(CANDIDATE / entry["artifact"])
        assert len(artifact.layers) == 2
        assert sum(layer.media_type == INSTANCE_MEDIA_TYPE for layer in artifact.layers) == 1
        assert not any(layer.media_type == SOLUTION_MEDIA_TYPE for layer in artifact.layers)
        instance = artifact.instance
        parameters = artifact.get_json(next(layer for layer in artifact.layers if layer.media_type == "application/json"))
        assert parameters == source["instance_data"]
        assert len(instance.raw.decision_variables) == parameters["N"] * parameters["T"] == entry["binary_variables"]
        assert len(instance.raw.constraints) == entry["constraints"]
        assert all(v.name == "x" and len(v.subscripts) == 2 for v in instance.raw.decision_variables)
        assert {c.name for c in instance.raw.constraints} == set(entry["constraint_families"])


def test_state_solution_roundtrip_accepts_feasible_and_rejects_dummy(small, tmp_path):
    # Find an independently feasible small schedule by exhaustive enumeration.
    import itertools
    from maintenance_test.io import load
    from maintenance_test.business import validate_business
    data = load(CANDIDATE / "instance_data/small_01.json")
    chosen = next(x for x in itertools.product(*data["compiled_data"]["job_options"])
                  if validate_business(data, x))
    selected = {(j, data["option_windows"][option]) for j, option in enumerate(chosen)}
    for label, values, feasible in [
        ("dummy", {v.id: 0.0 for v in small.raw.decision_variables}, False),
        ("valid", {v.id: float(tuple(v.subscripts) in selected) for v in small.raw.decision_variables}, True),
    ]:
        state = checked_state(small, values)
        path = tmp_path / f"{label}.ommx"
        evaluated = save_result(path, small, state, "test")
        artifact = Artifact.load_archive(path)
        instance_layer = next(x for x in artifact.layers if x.media_type == INSTANCE_MEDIA_TYPE)
        solution = artifact.get_solution(next(x for x in artifact.layers if x.media_type == SOLUTION_MEDIA_TYPE))
        restored = State.from_bytes(path.with_suffix(".state.pb").read_bytes())
        assert restored.entries == values
        assert solution.instance == instance_layer.digest
        assert solution.feasible == evaluated.feasible == feasible
        assert solution.objective == artifact.instance.evaluate(restored).objective


def test_variable_domains_and_noncontiguous_ids_are_checked(tmp_path):
    x = DecisionVariable.binary(17)
    instance = Instance.from_components(decision_variables=[x], objective=x, constraints=[], sense=Instance.MINIMIZE)
    path = tmp_path / "noncontiguous.ommx"
    save_instance(path, instance, {})
    save_instance(path, instance, {})  # Notebook reruns must replace outputs safely.
    restored = load_instance(path)
    assert checked_state(restored, {"17": 1}).entries == {17: 1.0}
    for value in [0.5, 2, -1]:
        assert not restored.evaluate(checked_state(restored, {17: value})).feasible
    for values in [{}, {0: 0}, {17: float("nan")}, {17: float("inf")}, {17: True}, {17: 0, "17": 1}]:
        with pytest.raises(ValueError):
            checked_state(restored, values)
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        json.loads('{"entries":{"17":0,"17":1}}', object_pairs_hook=no_duplicate_keys)


def test_native_transport_retains_every_small_coefficient_name_and_subscript(small, tmp_path):
    path = tmp_path / "model.txt"
    write_linear_model(small, path)
    tokens = iter(path.read_text().split())
    assert next(tokens) == "OMMX_LINEAR_V1"
    assert int(next(tokens)) == int(small.raw.sense)
    n, m = int(next(tokens)), int(next(tokens))
    def identity(item):
        assert int(next(tokens)) == item.id
        name = next(tokens)
        assert (bytes.fromhex(name).decode() if name != "-" else "") == (item.name or "")
        assert [int(next(tokens)) for _ in range(int(next(tokens)))] == item.subscripts
    def function(expression):
        assert float(next(tokens)) == expression.constant_term
        count = int(next(tokens))
        pairs = [(int(next(tokens)), float(next(tokens))) for _ in range(count)]
        assert len(dict(pairs)) == count
        assert dict(pairs) == expression.linear_terms
    assert n == len(small.raw.decision_variables) and m == len(small.raw.constraints)
    for variable in small.raw.decision_variables:
        identity(variable)
        assert int(next(tokens)) == int(variable.kind)
        assert float(next(tokens)) == variable.bound.lower
        assert float(next(tokens)) == variable.bound.upper
    function(small.raw.objective)
    for constraint in small.raw.constraints:
        identity(constraint)
        assert int(next(tokens)) == int(constraint.equality)
        function(constraint.function)
    assert list(tokens) == []


@pytest.mark.parametrize("language", ["python", "rust", "cpp"])
@pytest.mark.parametrize("feasible", [False, True])
def test_template_roundtrip_on_an_artifact_with_noncontiguous_ids(language, feasible, tmp_path):
    x, y = DecisionVariable.binary(17), DecisionVariable.binary(105)
    instance = Instance.from_components(decision_variables=[x, y], objective=x + 2 * y,
                                       constraints=[x + y == (0 if feasible else 1)], sense=Instance.MINIMIZE)
    artifact = tmp_path / "input with spaces.ommx"
    save_instance(artifact, instance, {})
    if language == "python":
        command = [sys.executable, str(CANDIDATE / "solvers/python/main.py")]
    else:
        binary = CANDIDATE / ("solvers/rust/target/release/maintenance-starter" if language == "rust"
                              else "solvers/cpp/maintenance-starter")
        if not binary.is_file():
            pytest.skip(f"Build the {language} template to enable this integration test")
        command = ([str(binary)] if language == "rust" else
                   [sys.executable, str(CANDIDATE / "tools/run_solver.py"), "--solver", str(binary)])
    output = tmp_path / f"{language} result.ommx"
    env = dict(os.environ)
    if language == "rust":
        env["PATH"] = ""  # Rust must not invoke Python or any other external executable.
    result = subprocess.run(command + [str(artifact), "--output", str(output)], text=True,
                            capture_output=True, check=True, cwd=CANDIDATE, env=env)
    summary = json.loads(result.stdout)
    assert "Variables: 2 (binary: 2)" in result.stderr
    assert "Constraints: 1 (equalities: 1, inequalities: 0)" in result.stderr
    assert "Objective: minimize" in result.stderr
    assert "Linear terms: 2; constant: 0" in result.stderr
    assert "id=17, bounds=[0, 1]" in result.stderr
    assert "+2*id=105" in result.stderr
    assert f"Feasible: {str(feasible).lower()}" in result.stderr
    assert ("not a valid scheduling cost" in result.stderr) == (not feasible)
    assert summary["feasible"] == feasible and summary["violated_constraints"] == (0 if feasible else 1)
    restored = Artifact.load_archive(output)
    solution = restored.get_solution(next(layer for layer in restored.layers if layer.media_type == SOLUTION_MEDIA_TYPE))
    assert solution.feasible == feasible
    assert solution.instance == next(layer.digest for layer in restored.layers if layer.media_type == INSTANCE_MEDIA_TYPE)
    assert len(solution.raw.constraints) == 1
    assert State.from_bytes(output.with_suffix(".state.pb").read_bytes()).entries == {17: 0.0, 105: 0.0}


@pytest.mark.parametrize("language", ["python", "rust", "cpp"])
def test_model_diagnostics_preserve_sense_signs_constants_and_mark_omissions(language, tmp_path):
    # This model differs from the maintenance data: maximize, negative coefficients,
    # a nonzero objective constant, and noncontiguous IDs. Truncated previews must
    # never truncate the actual evaluated objective or constraints.
    variables = [DecisionVariable.binary(7 + 10 * i) for i in range(8)]
    objective = -2 * variables[0] + sum(variables[1:]) + 3
    instance = Instance.from_components(decision_variables=variables, objective=objective,
        constraints=[-variables[0] + variables[1] <= 2], sense=Instance.MAXIMIZE)
    artifact = tmp_path / "input.ommx"
    output = tmp_path / "result.ommx"
    save_instance(artifact, instance, {})
    if language == "python":
        command = [sys.executable, str(CANDIDATE / "solvers/python/main.py")]
    else:
        binary = CANDIDATE / ("solvers/rust/target/release/maintenance-starter" if language == "rust"
                              else "solvers/cpp/maintenance-starter")
        if not binary.is_file():
            pytest.skip(f"Build the {language} template to enable this integration test")
        command = ([str(binary)] if language == "rust" else
                   [sys.executable, str(CANDIDATE / "tools/run_solver.py"), "--solver", str(binary)])
    result = subprocess.run(command + [str(artifact), "--output", str(output)],
                            capture_output=True, text=True, check=True)
    summary = json.loads(result.stdout)
    assert summary["feasible"] and summary["objective"] == 3
    assert "Objective: maximize" in result.stderr
    assert "Linear terms: 8; constant: 3" in result.stderr
    assert "[2 terms omitted]" in result.stderr
    assert "-1*id=7" in result.stderr and "<= 0" in result.stderr
    assert "inequalities: 1" in result.stderr
    artifact = Artifact.load_archive(output)
    restored = artifact.instance
    assert restored.raw.objective.constant_term == 3
    assert restored.raw.objective.linear_terms[7] == -2
    assert len(restored.raw.objective.linear_terms) == 8
