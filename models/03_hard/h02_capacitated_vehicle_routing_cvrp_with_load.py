"""Capacitated vehicle routing with load propagation constraints (H02_capacitated_vehicle_routing_cvrp_with_load.py).

The random locations and demands were drawn with the upstream seed and are stored in data/h02.json.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "h02.json").read_text())
CAPACITY, FLEET = 20, 4


def solve():
    xy = np.array(DATA["xy"])
    m = gp.Container()
    v = gp.Set(m, "v", records=range(len(xy)), description="depot 0 and customers")
    c = gp.Set(m, "c", domain=v, records=list(DATA["demand"]), description="customers")
    i, j = gp.Alias(m, "i", alias_with=v), gp.Alias(m, "j", alias_with=v)
    ci, cj = gp.Alias(m, "ci", alias_with=c), gp.Alias(m, "cj", alias_with=c)
    arc = gp.Set(m, "arc", domain=[v, v])
    arc[i, j] = gp.Ord(i) != gp.Ord(j)
    demand = gp.Parameter(m, "demand", domain=v, records=list(DATA["demand"].items()))
    distance = gp.Parameter(
        m,
        "distance",
        domain=[v, v],
        records=np.linalg.norm(xy[:, None] - xy[None], axis=2),
    )

    x = gp.Variable(m, "x", type="binary", domain=[v, v], description="a vehicle drives from i to j")
    load = gp.Variable(m, "load", domain=v, description="load after serving the customer")
    load.lo[c] = demand[c]
    load.up[c] = CAPACITY
    leave = gp.Equation(m, "leave", domain=v)
    leave[c] = gp.Sum(arc[c, j], x[c, j]) == 1
    enter = gp.Equation(m, "enter", domain=v)
    enter[c] = gp.Sum(arc[i, c], x[i, c]) == 1
    depot = gp.Equation(m, "depot")
    depot[...] = gp.Sum(c, x["0", c]) == gp.Sum(c, x[c, "0"])
    fleet = gp.Equation(m, "fleet")
    fleet[...] = gp.Sum(c, x["0", c]) <= FLEET
    load_flow = gp.Equation(m, "load_flow", domain=[v, v])
    load_flow[ci, cj].where[arc[ci, cj]] = load[cj] >= load[ci] + demand[cj] - CAPACITY * (1 - x[ci, cj])

    model = gp.Model(
        m,
        "cvrp",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(arc, distance[arc] * x[arc]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    used = [a for a, level in x.toDict().items() if level > 0.5]
    successor = {a: b for a, b in used if a != "0"}
    routes = []
    for start in (b for a, b in used if a == "0"):
        route = [start]
        while successor[route[-1]] != "0":
            route.append(successor[route[-1]])
        routes.append(route)
    return {"objective": model.objective_value, "routes": routes}


if __name__ == "__main__":
    print(solve())
