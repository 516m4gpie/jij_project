"""Small exact oracle and independent business-rule regression checks."""
import copy
import itertools
from pathlib import Path
import random

import highspy
import pytest

from maintenance_test.io import load, validate
from maintenance_test.business import validate_business
from maintenance_test.model import compile_instance

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def small():
    return load(ROOT / "instance_data/small_01.json")


@pytest.fixture(scope="module")
def exact(small):
    feasible = [(validate(small, x)["objective"], x)
                for x in itertools.product(*small["compiled_data"]["job_options"])
                if validate_business(small, x)]
    assert feasible, "The independent exhaustive oracle found no feasible assignment"
    return min(feasible)


def test_jijmodeling_optimum_matches_exhaustive_oracle(small, exact, tmp_path):
    instance = compile_instance(small["instance_data"])
    path = tmp_path / "small.mps.gz"
    instance.save_mps(str(path))
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("time_limit", 5)
    assert h.readModel(str(path)) == highspy.HighsStatus.kOk
    h.run()
    assert h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    assert h.getObjectiveValue() == exact[0]


@pytest.mark.parametrize("kind", ["line", "crew", "regional_outage", "acceptance_inspection", "site_entry", "parts_stock"])
def test_each_business_family_can_reject_a_schedule(small, exact, kind):
    data = copy.deepcopy(small)
    chosen = exact[1]
    p = data["instance_data"]
    j, o = 0, chosen[0]
    job = data["jobs"][j]
    t = data["option_windows"][o]
    if kind in {"line", "crew"}:
        # Six jobs in four windows must have a simultaneous pair.
        groups = p[kind + "_jobs"]
        groups[:] = [list(range(p["N"]))] + [[] for _ in groups[1:]]
    elif kind == "regional_outage":
        p["outage_capacity"][job["zone"]][t] = 0
    elif kind == "acceptance_inspection":
        p["review_capacity"][job["zone"]][t + job["inspection_lag"]] = 0
    elif kind == "site_entry":
        p["entry_capacity"][job["zone"]][job["vendor"]][t] = 0
    else:
        p["stock_available"][job["part"]][t] = 0
    # The old matrix is deliberately left unchanged: business checks are independent.
    assert validate(data, chosen)["feasible"]
    assert not validate_business(data, chosen)


@pytest.mark.parametrize("rule", ["release", "deadline", "blackout"])
def test_calendar_parameters_are_checked_independently(small, exact, rule):
    data = copy.deepcopy(small)
    chosen = exact[1]
    window = data["option_windows"][chosen[0]]
    p = data["instance_data"]
    if rule == "release":
        p["release"][0] = window + 1
    elif rule == "deadline":
        p["deadline"][0] = window + p["review_lag"][0] - 1
    else:
        p["blackout"][0][window] = 1
    assert validate(data, chosen)["feasible"]
    assert not validate_business(data, chosen)


def test_explicit_model_retains_all_ten_business_families(small):
    p = copy.deepcopy(small["instance_data"])
    p["release"][0] = 1
    p["deadline"][1] = p["review_lag"][1]
    p["blackout"][2][0] = 1
    model = compile_instance(p)
    assert {c.name for c in model.raw.constraints} == {
        "one_start_per_order", "release_date", "completion_deadline", "start_blackout",
        "line_capacity", "crew_capacity", "regional_outage", "delayed_acceptance_review",
        "contractor_site_entry", "cumulative_parts_stock"}
    assert all(len(v.subscripts) == 2 for v in model.raw.decision_variables)


def test_review_shift_and_stock_prefix_are_present_in_actual_model(small):
    p = small["instance_data"]
    model = compile_instance(p)
    ids = {tuple(v.subscripts): v.id for v in model.raw.decision_variables}
    job = small["jobs"][0]
    review_window = 1 + p["review_lag"][0]
    review = next(c for c in model.raw.constraints if c.name == "delayed_acceptance_review"
                  and c.subscripts == [job["zone"], review_window])
    assert review.function.linear_terms[ids[0, 1]] == p["review_units"][0]
    assert ids[0, 0] not in review.function.linear_terms
    stock = next(c for c in model.raw.constraints if c.name == "cumulative_parts_stock"
                 and c.subscripts == [job["part"], 2])
    assert all(stock.function.linear_terms[ids[0, t]] == p["part_units"][0] for t in [0, 1, 2])
    assert ids[0, 3] not in stock.function.linear_terms


def test_matrix_and_business_validation_agree_on_random_schedules(small):
    rng = random.Random(2026)
    for _ in range(100):
        chosen = [rng.choice(row) for row in small["compiled_data"]["job_options"]]
        assert validate(small, chosen)["feasible"] == validate_business(small, chosen)


def test_invalid_option_membership_and_partial_schedules(small, exact):
    chosen = list(exact[1])
    assert not validate(small, chosen[:-1])["valid_assignment"]
    chosen[0] = chosen[1]
    assert not validate(small, chosen)["valid_assignment"]
    chosen[0] = True
    assert not validate(small, chosen)["valid_assignment"]
