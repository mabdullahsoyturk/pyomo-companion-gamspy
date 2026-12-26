"""Benders decomposition for capacitated facility location (H10_benders_decomposition_for_facility_location.py).

The master problem chooses the sites, the transport LP returns duals for an optimality cut. Unmet
demand is penalized, so no feasibility cuts are needed. The full MILP is solved as a check.
The random instance was drawn with the upstream seed and is stored in data/h10.json.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "h10.json").read_text())
SHORTAGE_PENALTY, MAX_ITERATIONS = 1000.0, 50


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(DATA["demand"])), description="customers")
    j = gp.Set(
        m,
        "j",
        records=[f"site{k}" for k in range(len(DATA["fixed"]))],
        description="sites",
    )
    it = gp.Set(
        m,
        "it",
        records=[f"it{k}" for k in range(1, MAX_ITERATIONS + 1)],
        description="iterations",
    )
    cut = gp.Set(m, "cut", domain=it, description="iterations with a cut")
    demand = gp.Parameter(m, "demand", domain=i, records=np.array(DATA["demand"]))
    capacity = gp.Parameter(m, "capacity", domain=j, records=np.array(DATA["capacity"]))
    fixed = gp.Parameter(m, "fixed", domain=j, records=np.array(DATA["fixed"]))
    transport = gp.Parameter(m, "transport", domain=[i, j], records=np.array(DATA["transport"]))
    chosen = gp.Parameter(m, "chosen", domain=j, description="sites proposed by the master problem")
    cut_value = gp.Parameter(m, "cut_value", domain=it)
    cut_slope = gp.Parameter(m, "cut_slope", domain=[it, j])
    cut_point = gp.Parameter(m, "cut_point", domain=[it, j])

    x = gp.Variable(m, "x", type="positive", domain=[i, j])
    short = gp.Variable(m, "short", type="positive", domain=i)
    y = gp.Variable(m, "y", type="binary", domain=j)
    theta = gp.Variable(m, "theta", type="positive", description="estimate of the transport cost")

    # subproblem for given sites
    serve = gp.Equation(m, "serve", domain=i)
    serve[i] = gp.Sum(j, x[i, j]) + short[i] == demand[i]
    limit = gp.Equation(m, "limit", domain=j)
    limit[j] = gp.Sum(i, x[i, j]) <= capacity[j] * chosen[j]
    link = gp.Equation(m, "link", domain=[i, j])
    link[i, j] = x[i, j] <= demand[i] * chosen[j]
    subproblem = gp.Model(
        m,
        "subproblem",
        equations=[serve, limit, link],
        problem="LP",
        sense="min",
        objective=gp.Sum([i, j], transport[i, j] * x[i, j]) + SHORTAGE_PENALTY * gp.Sum(i, short[i]),
    )

    # master problem
    enough = gp.Equation(m, "enough")
    enough[...] = gp.Sum(j, capacity[j] * y[j]) >= gp.Sum(i, demand[i])
    optimality = gp.Equation(m, "optimality", domain=it)
    optimality[cut[it]] = theta >= cut_value[it] + gp.Sum(j, cut_slope[it, j] * (y[j] - cut_point[it, j]))
    master = gp.Model(
        m,
        "master",
        equations=[enough, optimality],
        problem="MIP",
        sense="min",
        objective=gp.Sum(j, fixed[j] * y[j]) + theta,
    )

    exact = gp.Options(relative_optimality_gap=0)
    lower, upper = -np.inf, np.inf
    for iteration in it.toList():
        master.solve(options=exact)
        assert master.status == gp.ModelStatus.OptimalGlobal
        lower = master.objective_value
        chosen[j] = gp.math.Round(y.l[j])
        subproblem.solve()
        assert subproblem.status == gp.ModelStatus.OptimalGlobal
        fixed_cost = master.objective_value - float(theta.toValue())
        upper = min(upper, fixed_cost + subproblem.objective_value)
        if (upper - lower) / upper < 1e-6:
            break
        cut_value[iteration] = subproblem.objective_value
        cut_slope[iteration, j] = limit.m[j] * capacity[j] + gp.Sum(i, link.m[i, j] * demand[i])
        cut_point[iteration, j] = chosen[j]
        cut[iteration] = True

    # full model
    full_serve = gp.Equation(m, "full_serve", domain=i)
    full_serve[i] = gp.Sum(j, x[i, j]) == demand[i]
    full_limit = gp.Equation(m, "full_limit", domain=j)
    full_limit[j] = gp.Sum(i, x[i, j]) <= capacity[j] * y[j]
    full_link = gp.Equation(m, "full_link", domain=[i, j])
    full_link[i, j] = x[i, j] <= demand[i] * y[j]
    full = gp.Model(
        m,
        "full",
        equations=[full_serve, full_limit, full_link],
        problem="MIP",
        sense="min",
        objective=gp.Sum(j, fixed[j] * y[j]) + gp.Sum([i, j], transport[i, j] * x[i, j]),
    )
    full.solve(options=exact)
    assert full.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": upper,
        "iterations": int(iteration.removeprefix("it")),
        "full_milp": full.objective_value,
        "open": [site.removeprefix("site") for site, level in y.toDict().items() if level > 0.5],
    }


if __name__ == "__main__":
    print(solve())
