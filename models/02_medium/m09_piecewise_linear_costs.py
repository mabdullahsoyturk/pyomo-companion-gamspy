"""Purchasing from two suppliers with concave piecewise linear costs (M09_piecewise_linear_costs.py).

Pyomo's `Piecewise` component with `pw_repn="INC"` is written out as the incremental formulation:
the segments are filled one after the other, which a binary variable per interior breakpoint enforces.
"""

import gamspy as gp

BREAKPOINTS = {"A": [0, 500, 1000, 1500], "B": [0, 400, 800, 1200]}
COSTS = {"A": [0, 50000, 90000, 120000], "B": [0, 44000, 80000, 108000]}
NEED = 1500


def solve():
    m = gp.Container()
    s = gp.Set(m, "s", records=list(BREAKPOINTS), description="suppliers")
    k = gp.Set(m, "k", records=range(4), description="breakpoints")
    segment = gp.Set(
        m,
        "segment",
        domain=k,
        records=range(1, 4),
        description="segment ending at the breakpoint",
    )
    point = gp.Parameter(
        m,
        "point",
        domain=[s, k],
        records=[(a, n, v) for a, row in BREAKPOINTS.items() for n, v in enumerate(row)],
    )
    value = gp.Parameter(
        m,
        "value",
        domain=[s, k],
        records=[(a, n, v) for a, row in COSTS.items() for n, v in enumerate(row)],
    )

    quantity = gp.Variable(m, "quantity", type="positive", domain=s)
    cost = gp.Variable(m, "cost", type="positive", domain=s)
    fill = gp.Variable(
        m,
        "fill",
        type="positive",
        domain=[s, k],
        description="used fraction of the segment",
    )
    fill.up[s, k] = 1
    full = gp.Variable(
        m,
        "full",
        type="binary",
        domain=[s, k],
        description="segment is full, the next may be used",
    )

    define_quantity = gp.Equation(m, "define_quantity", domain=s)
    define_quantity[s] = quantity[s] == point[s, "0"] + gp.Sum(
        segment[k], (point[s, k] - point[s, k.lag(1)]) * fill[s, k]
    )
    define_cost = gp.Equation(m, "define_cost", domain=s)
    define_cost[s] = cost[s] == value[s, "0"] + gp.Sum(segment[k], (value[s, k] - value[s, k.lag(1)]) * fill[s, k])
    full_before = gp.Equation(m, "full_before", domain=[s, k])
    full_before[s, segment[k]].where[~k.last] = full[s, k] <= fill[s, k]
    then_next = gp.Equation(m, "then_next", domain=[s, k])
    then_next[s, segment[k]].where[~k.last] = fill[s, k.lead(1)] <= full[s, k]
    need = gp.Equation(m, "need")
    need[...] = gp.Sum(s, quantity[s]) == NEED

    model = gp.Model(
        m,
        "purchasing",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(s, cost[s]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "quantity": quantity.toDict(),
        "cost": cost.toDict(),
    }


if __name__ == "__main__":
    print(solve())
