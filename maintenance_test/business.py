"""Validate directly from business parameters, independently of the sparse matrix."""
from collections import defaultdict


def validate_business(data, chosen):
    p, d = data["instance_data"], data["compiled_data"]
    if len(chosen) != p["N"]:
        return False
    membership = {}
    for kind in ["line", "crew", "zone", "part"]:
        group_of = {}
        for key, jobs in enumerate(p[kind + "_jobs"]):
            for j in jobs:
                if j in group_of:
                    return False
                group_of[j] = key
        if set(group_of) != set(range(p["N"])):
            return False
        membership[kind] = group_of
    lines, crews, outage, review, entry, consumption = (defaultdict(int) for _ in range(6))
    for j, o in enumerate(chosen):
        if type(o) is not int or o not in d["job_options"][j]:
            return False
        t = data["option_windows"][o]
        if t < p["release"][j] or t + p["review_lag"][j] > p["deadline"][j] or p["blackout"][j][t]:
            return False
        l, c, z, k = (membership[kind][j] for kind in ["line", "crew", "zone", "part"])
        lines[l, t] += 1
        crews[c, t] += 1
        outage[z, t] += p["outage_units"][j]
        review[z, t + p["review_lag"][j]] += p["review_units"][j]
        entry[z, p["vendor"][j], t] += 1
        consumption[k, t] += p["part_units"][j]
    if any(v > 1 for v in lines.values()) or any(v > 1 for v in crews.values()):
        return False
    if any(v > p["outage_capacity"][z][t] for (z, t), v in outage.items()):
        return False
    if any(v > p["review_capacity"][z][s] for (z, s), v in review.items()):
        return False
    if any(v > p["entry_capacity"][z][c][t] for (z, c, t), v in entry.items()):
        return False
    for k in range(p["P"]):
        consumed = 0
        for t in range(p["T"]):
            consumed += consumption[k, t]
            if consumed > p["stock_available"][k][t]:
                return False
    return True
