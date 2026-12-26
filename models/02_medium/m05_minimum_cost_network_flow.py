"""Minimum cost flow over a sparse set of capacitated arcs (M05_minimum_cost_network_flow.py)."""

import gamspy as gp

ARCS = {  # (from, to): (unit cost, capacity)
    ("P1", "H1"): (2, 50),
    ("P1", "H2"): (4, 40),
    ("P2", "H1"): (3, 30),
    ("P2", "H2"): (1, 40),
    ("H1", "C1"): (3, 40),
    ("H1", "C2"): (4, 40),
    ("H2", "C2"): (2, 30),
    ("H2", "C3"): (3, 40),
    ("H1", "H2"): (1, 20),
    ("P1", "C1"): (7, 20),
}
SUPPLY = {"P1": 60, "P2": 40, "H1": 0, "H2": 0, "C1": -30, "C2": -40, "C3": -30}


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=list(SUPPLY), description="nodes")
    k = gp.Alias(m, "k", alias_with=n)
    arc = gp.Set(m, "arc", domain=[n, k], records=list(ARCS))
    supply = gp.Parameter(
        m,
        "supply",
        domain=n,
        records=list(SUPPLY.items()),
        description="negative for demand",
    )
    cost = gp.Parameter(m, "cost", domain=[n, k], records=[(*a, c) for a, (c, _) in ARCS.items()])
    capacity = gp.Parameter(m, "capacity", domain=[n, k], records=[(*a, u) for a, (_, u) in ARCS.items()])

    flow = gp.Variable(m, "flow", type="positive", domain=[n, k])
    flow.up[arc] = capacity[arc]
    balance = gp.Equation(m, "balance", domain=n)
    balance[n] = gp.Sum(arc[n, k], flow[n, k]) - gp.Sum(arc[k, n], flow[k, n]) == supply[n]

    model = gp.Model(
        m,
        "network_flow",
        equations=[balance],
        problem="LP",
        sense="min",
        objective=gp.Sum(arc, cost[arc] * flow[arc]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "flow": {a: f for a, f in flow.toDict().items() if f > 1e-6},
    }


if __name__ == "__main__":
    print(solve())
