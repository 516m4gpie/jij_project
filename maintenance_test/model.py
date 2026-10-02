"""Customer-level JijModeling 2 formulation, with explicit business indices."""
import jijmodeling as jm


@jm.Problem.define("MultiSiteMaintenance", sense=jm.ProblemSense.MINIMIZE)
def problem(p: jm.DecoratedProblem):
    N = p.Length(description="Work orders")
    T = p.Length(description="Maintenance windows")
    S = p.Length(description="Review windows, including the tail after maintenance")
    L = p.Length(description="Production lines")
    C = p.Length(description="Qualified crews")
    Z = p.Length(description="Site/region groups")
    V = p.Length(description="Contractors")
    P = p.Length(description="Part types")
    line_jobs = p.Natural(ndim=2, jagged=True, description="Orders assigned to each line")
    crew_jobs = p.Natural(ndim=2, jagged=True, description="Orders assigned to each crew")
    zone_jobs = p.Natural(ndim=2, jagged=True, description="Orders at each site/region")
    part_jobs = p.Natural(ndim=2, jagged=True, description="Orders requiring each part type")
    vendor = p.Natural(shape=N, description="Contractor assigned to each order")
    release = p.Natural(shape=N)
    deadline = p.Natural(shape=N, description="Completion deadline, including review")
    review_lag = p.Natural(shape=N)
    blackout = p.Natural(shape=(N, T), description="1 forbids a maintenance start")
    outage_units = p.Float(shape=N)
    review_units = p.Float(shape=N)
    part_units = p.Float(shape=N)
    outage_capacity = p.Float(shape=(Z, T))
    review_capacity = p.Float(shape=(Z, S))
    entry_capacity = p.Float(shape=(Z, V, T))
    stock_available = p.Float(shape=(P, T), description="Cumulative available stock")
    cost = p.Float(shape=(N, T))

    x = p.BinaryVar(shape=(N, T), description="x[j,t]=1 if order j starts in window t")
    p += jm.sum(cost[j, t] * x[j, t] for j in N for t in T)
    p += p.Constraint("one_start_per_order", [jm.sum(x[j, t] for t in T) == 1 for j in N])
    p += p.Constraint("release_date", [x[j, t] == 0 for j in N for t in T if t < release[j]])
    p += p.Constraint("completion_deadline", [
        x[j, t] == 0 for j in N for t in T if t + review_lag[j] > deadline[j]
    ])
    p += p.Constraint("start_blackout", [x[j, t] == 0 for j in N for t in T if blackout[j, t] == 1])
    p += p.Constraint("line_capacity", [
        jm.sum(x[j, t] for j in line_jobs[l]) <= 1 for l in L for t in T
    ])
    p += p.Constraint("crew_capacity", [
        jm.sum(x[j, t] for j in crew_jobs[c]) <= 1 for c in C for t in T
    ])
    p += p.Constraint("regional_outage", [
        jm.sum(outage_units[j] * x[j, t] for j in zone_jobs[z]) <= outage_capacity[z, t]
        for z in Z for t in T
    ])
    p += p.Constraint("delayed_acceptance_review", [
        jm.sum(review_units[j] * x[j, t]
               for j in zone_jobs[z] for t in T if t + review_lag[j] == s) <= review_capacity[z, s]
        for z in Z for s in S
    ])
    p += p.Constraint("contractor_site_entry", [
        jm.sum(x[j, t] for j in zone_jobs[z] if vendor[j] == v) <= entry_capacity[z, v, t]
        for z in Z for v in V for t in T
    ])
    p += p.Constraint("cumulative_parts_stock", [
        jm.sum(part_units[j] * x[j, t] for j in part_jobs[k] for t in T if t <= s) <= stock_available[k, s]
        for k in P for s in T
    ])


def compile_instance(instance_data):
    """Compile the business model; no generic resource matrix is an input."""
    return problem.eval(instance_data)
