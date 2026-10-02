"""Canonical JSON data, native protocol and independent exact validation."""
from __future__ import annotations
import json
from pathlib import Path


def load(path):
    data = json.loads(Path(path).read_text())
    assert data["schema_version"] == 2
    d = data["compiled_data"]
    assert data["instance_data"]["N"] == d["N"] == len(data["jobs"])
    n, r, o = (d[k] for k in ("N", "R", "O"))
    assert n > 0 and r > 0 and o > 0
    assert len(d["job_options"]) == n and len(d["capacity"]) == r
    assert len(d["cost"]) == o
    assert len(d["resource_options"]) == len(d["resource_amounts"]) == r
    assert sorted(v for row in d["job_options"] for v in row) == list(range(o))
    assert all(row for row in d["job_options"])
    assert all(type(c) is int and c >= 0 for c in d["capacity"] + d["cost"])
    for options, amounts in zip(d["resource_options"], d["resource_amounts"], strict=True):
        assert len(options) == len(amounts) and len(options) == len(set(options))
        assert all(type(v) is int and 0 <= v < o for v in options)
        assert all(type(a) is int and a > 0 for a in amounts)
    return data


def option_usages(d):
    usages = [[] for _ in range(d["O"])]
    for resource, (options, amounts) in enumerate(zip(d["resource_options"], d["resource_amounts"], strict=True)):
        for option, amount in zip(options, amounts, strict=True):
            usages[option].append((resource, amount))
    return usages


def validate(data, chosen):
    """Recompute all constraints from scratch using Python integers."""
    d = data["compiled_data"]
    if len(chosen) != d["N"]:
        return {"valid_assignment": False, "feasible": False, "error": "Expected one option ID per work order"}
    for j, o in enumerate(chosen):
        if type(o) is not int or o not in d["job_options"][j]:
            return {"valid_assignment": False, "feasible": False, "error": f"Invalid option for work order {j}"}
    selected = set(chosen)
    violated = []
    total = 0
    for r, (options, amounts, cap) in enumerate(zip(d["resource_options"], d["resource_amounts"], d["capacity"], strict=True)):
        used = sum(a for o, a in zip(options, amounts, strict=True) if o in selected)
        if used > cap:
            total += used - cap
            violated.append({"resource": r, "name": data["resources"][r]["name"], "used": used, "capacity": cap})
    return {"valid_assignment": True, "feasible": not violated,
            "objective": sum(d["cost"][o] for o in chosen),
            "total_violation": total, "violated_resource_count": len(violated),
            "violations": violated[:20]}


def write_native(data, path):
    d = data["compiled_data"]
    usages = option_usages(d)
    job_of = [0] * d["O"]
    for j, options in enumerate(d["job_options"]):
        for o in options:
            job_of[o] = j
    with Path(path).open("w") as f:
        f.write(f'MNT2\n{d["N"]} {d["R"]} {d["O"]}\n')
        f.write(" ".join(map(str, d["capacity"])) + "\n")
        for o, usage in enumerate(usages):
            row = [job_of[o], data["option_windows"][o], d["cost"][o], len(usage)]
            row.extend(v for pair in usage for v in pair)
            f.write(" ".join(map(str, row)) + "\n")
        p = data["instance_data"]
        f.write("STRUCTURE1\n")
        f.write(" ".join(str(p[k]) for k in ["T", "S", "L", "C", "Z", "V", "P"]) + "\n")
        fields = ["line", "crew", "zone", "vendor", "part", "part_units", "outage_units",
                  "inspection_units", "inspection_lag", "release_window", "completion_deadline"]
        for job in data["jobs"]:
            blocked = job["unavailable_start_windows"]
            f.write(" ".join(map(str, [*(job[k] for k in fields), len(blocked), *blocked])) + "\n")
        for resource in data["resources"]:
            f.write(f'{resource["kind"]} {resource["key"]} {resource["window"]}\n')
