"""Transportation from three warehouses to four stores (E03_the_transportation_problem.py)."""

import gamspy as gp
import pandas as pd

SUPPLY = {"W1": 300, "W2": 400, "W3": 500}
DEMAND = {"S1": 250, "S2": 350, "S3": 400, "S4": 200}
COST = pd.DataFrame(
    [[8, 6, 10, 9], [9, 12, 13, 7], [14, 9, 16, 5]],
    index=list(SUPPLY),
    columns=list(DEMAND),
)


def solve():
    m = gp.Container()
    w = gp.Set(m, "w", records=list(SUPPLY), description="warehouses")
    s = gp.Set(m, "s", records=list(DEMAND), description="stores")
    supply = gp.Parameter(m, "supply", domain=w, records=list(SUPPLY.items()))
    demand = gp.Parameter(m, "demand", domain=s, records=list(DEMAND.items()))
    cost = gp.Parameter(m, "cost", domain=[w, s], records=COST, uels_on_axes=True)

    x = gp.Variable(m, "x", type="positive", domain=[w, s], description="units shipped")
    supply_limit = gp.Equation(m, "supply_limit", domain=w)
    supply_limit[w] = gp.Sum(s, x[w, s]) <= supply[w]
    meet_demand = gp.Equation(m, "meet_demand", domain=s)
    meet_demand[s] = gp.Sum(w, x[w, s]) >= demand[s]

    model = gp.Model(
        m,
        "transport",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum([w, s], cost[w, s] * x[w, s]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "shipments": x.toDict()}


if __name__ == "__main__":
    print(solve())
