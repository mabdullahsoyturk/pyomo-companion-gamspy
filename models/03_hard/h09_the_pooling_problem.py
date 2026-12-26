"""Haverly's pooling problem, multistart local solves and a global solve (H09_the_pooling_problem.py).

The 20 random starting points were drawn with the upstream seed and are stored in data/h09.json.
Upstream uses Ipopt and Couenne; here Ipopt gives the local optima and SCIP the global one.
"""

import json
from pathlib import Path

import gamspy as gp

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "h09.json").read_text())


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=["x", "y"], description="products")
    s = gp.Set(m, "s", records=["A", "B"], description="crudes feeding the pool")
    price = gp.Parameter(m, "price", domain=p, records=[("x", 9), ("y", 15)])
    demand = gp.Parameter(m, "demand", domain=p, records=[("x", 100), ("y", 200)])
    max_sulfur = gp.Parameter(m, "max_sulfur", domain=p, records=[("x", 2.5), ("y", 1.5)])
    cost = gp.Parameter(m, "cost", domain=s, records=[("A", 6), ("B", 16)])
    sulfur = gp.Parameter(m, "sulfur", domain=s, records=[("A", 3), ("B", 1)])
    c_cost, c_sulfur = 10, 2

    crude = gp.Variable(m, "crude", type="positive", domain=s)
    crude.up[s] = 300
    from_pool = gp.Variable(m, "from_pool", type="positive", domain=p)
    from_pool.up[p] = demand[p]
    direct = gp.Variable(m, "direct", type="positive", domain=p, description="crude C blended directly")
    direct.up[p] = demand[p]
    quality = gp.Variable(m, "quality", description="sulfur content of the pool")
    quality.lo, quality.up = 1, 3

    mass = gp.Equation(m, "mass")
    mass[...] = gp.Sum(s, crude[s]) == gp.Sum(p, from_pool[p])
    pool_sulfur = gp.Equation(m, "pool_sulfur")
    pool_sulfur[...] = gp.Sum(s, sulfur[s] * crude[s]) == quality * gp.Sum(p, from_pool[p])
    specification = gp.Equation(m, "specification", domain=p)
    specification[p] = quality * from_pool[p] + c_sulfur * direct[p] <= max_sulfur[p] * (from_pool[p] + direct[p])
    sales = gp.Equation(m, "sales", domain=p)
    sales[p] = from_pool[p] + direct[p] <= demand[p]

    model = gp.Model(
        m,
        "pooling",
        equations=m.getEquations(),
        problem="QCP",
        sense="max",
        objective=gp.Sum(p, price[p] * (from_pool[p] + direct[p]))
        - gp.Sum(s, cost[s] * crude[s])
        - c_cost * gp.Sum(p, direct[p]),
    )

    found = {}
    for start in DATA["starts"]:
        crude.l["A"], crude.l["B"] = start["A"], start["B"]
        from_pool.l["x"], from_pool.l["y"] = start["px"], start["py"]
        direct.l["x"], direct.l["y"] = start["cx"], start["cy"]
        quality.l = start["q"]
        model.solve(solver="IPOPT")
        assert model.status == gp.ModelStatus.OptimalLocal
        profit = round(model.objective_value)
        found[profit] = found.get(profit, 0) + 1

    model.solve(solver="SCIP", options=gp.Options(relative_optimality_gap=1e-8))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "local_optima": sorted(found),
        "times_found": found,
        "quality": float(quality.toValue()),
    }


if __name__ == "__main__":
    print(solve())
