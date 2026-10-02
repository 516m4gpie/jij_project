"""Build business-indexed parameters from order records and capacity calendars."""


def from_records(data):
    """Convert generator records; never read resource incidence coefficients."""
    jobs, d = data["jobs"], data["compiled_data"]
    n, t = len(jobs), data["num_windows"]
    counts = {field: max(job[field] for job in jobs) + 1
              for field in ["line", "crew", "zone", "vendor", "part"]}
    l, c, z, v, k = (counts[field] for field in ["line", "crew", "zone", "vendor", "part"])
    s = t + max(job["inspection_lag"] for job in jobs)
    p = {"N": n, "T": t, "S": s, "L": l, "C": c, "Z": z, "V": v, "P": k}
    for field in ["line", "crew", "zone", "part"]:
        groups = [[] for _ in range(counts[field])]
        for j, job in enumerate(jobs):
            groups[job[field]].append(j)
        p[field + "_jobs"] = groups
    for name, field in [("vendor", "vendor"), ("release", "release_window"),
                        ("deadline", "completion_deadline"), ("review_lag", "inspection_lag"),
                        ("outage_units", "outage_units"), ("review_units", "inspection_units"),
                        ("part_units", "part_units")]:
        p[name] = [job[field] for job in jobs]
    p["blackout"] = [[int(w in job["unavailable_start_windows"]) for w in range(t)] for job in jobs]
    p["cost"] = [[0] * t for _ in jobs]
    for j, options in enumerate(d["job_options"]):
        for o in options:
            p["cost"][j][data["option_windows"][o]] = d["cost"][o]
    p["outage_capacity"] = [[0] * t for _ in range(z)]
    p["review_capacity"] = [[0] * s for _ in range(z)]
    p["entry_capacity"] = [[[0] * t for _ in range(v)] for _ in range(z)]
    p["stock_available"] = [[0] * t for _ in range(k)]
    for row, cap in zip(data["resources"], d["capacity"], strict=True):
        kind, key, w = row["kind"], row["key"], row["window"]
        if kind == "regional_outage":
            p["outage_capacity"][key][w] = cap
        elif kind == "acceptance_inspection":
            p["review_capacity"][key][w] = cap
        elif kind == "site_entry":
            p["entry_capacity"][key // v][key % v][w] = cap
        elif kind == "parts_stock":
            p["stock_available"][key][w] = cap
    # Empty checkpoints omitted by the option representation have no demand.
    for stock in p["stock_available"]:
        for w in range(1, t):
            stock[w] = max(stock[w], stock[w - 1])
    return p
