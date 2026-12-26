"""Three-job job shop, disjunctions in big-M form (H05_job_shop_scheduling_with_generalized_disjunctive.py).

Upstream states the machine conflicts as Pyomo.GDP disjunctions and transforms them with `gdp.bigm`;
here the resulting big-M constraints are written directly, with one binary variable per pair of operations.
"""

import gamspy as gp

JOBS = {  # job: operations as (machine, hours)
    "J1": [("M1", 3), ("M2", 2), ("M3", 2)],
    "J2": [("M1", 2), ("M3", 1), ("M2", 4)],
    "J3": [("M2", 4), ("M3", 3)],
}
OPERATIONS = {(j, f"op{k + 1}"): op for j, ops in JOBS.items() for k, op in enumerate(ops)}
HORIZON = sum(hours for _, hours in OPERATIONS.values())


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=list(JOBS), description="jobs")
    k = gp.Set(m, "k", records=["op1", "op2", "op3"], description="position in the job")
    i = gp.Set(m, "i", records=["M1", "M2", "M3"], description="machines")
    jj, kk = gp.Alias(m, "jj", alias_with=j), gp.Alias(m, "kk", alias_with=k)
    op = gp.Set(m, "op", domain=[j, k], records=list(OPERATIONS))
    on = gp.Set(
        m,
        "on",
        domain=[j, k, i],
        records=[(*o, machine) for o, (machine, _) in OPERATIONS.items()],
    )
    hours = gp.Parameter(m, "hours", domain=[j, k], records=[(*o, h) for o, (_, h) in OPERATIONS.items()])
    pair = gp.Set(
        m,
        "pair",
        domain=[j, k, jj, kk],
        description="operations of two jobs on the same machine",
    )
    pair[j, k, jj, kk] = (gp.Ord(j) < gp.Ord(jj)) & gp.Sum(i.where[on[j, k, i] & on[jj, kk, i]], 1)

    start = gp.Variable(m, "start", type="positive", domain=[j, k])
    start.up[j, k] = HORIZON
    makespan = gp.Variable(m, "makespan", type="positive")
    first = gp.Variable(
        m,
        "first",
        type="binary",
        domain=[j, k, jj, kk],
        description="(j,k) precedes (jj,kk)",
    )
    precedence = gp.Equation(m, "precedence", domain=[j, k])
    precedence[j, k].where[op[j, k.lead(1)]] = start[j, k.lead(1)] >= start[j, k] + hours[j, k]
    finish = gp.Equation(m, "finish", domain=[j, k])
    finish[op[j, k]] = makespan >= start[j, k] + hours[j, k]
    either = gp.Equation(m, "either", domain=[j, k, jj, kk])
    either[pair[j, k, jj, kk]] = start[j, k] + hours[j, k] <= start[jj, kk] + (HORIZON + hours[j, k]) * (
        1 - first[j, k, jj, kk]
    )
    other = gp.Equation(m, "other", domain=[j, k, jj, kk])
    other[pair[j, k, jj, kk]] = (
        start[jj, kk] + hours[jj, kk] <= start[j, k] + (HORIZON + hours[jj, kk]) * first[j, k, jj, kk]
    )

    model = gp.Model(
        m,
        "job_shop",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=makespan,
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "start": start.toDict()}


if __name__ == "__main__":
    print(solve())
