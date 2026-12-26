"""Capacitated facility location with fixed costs (M01_capacitated_facility_location.py).

The random customers were drawn with the upstream seed and are stored in data/m01.json.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "m01.json").read_text())
UNIT_COST = 1.2


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(DATA["demand"])), description="customers")
    j = gp.Set(m, "j", records=range(len(DATA["fixed"])), description="sites")
    demand = gp.Parameter(m, "demand", domain=i, records=np.array(DATA["demand"]))
    fixed = gp.Parameter(m, "fixed", domain=j, records=np.array(DATA["fixed"]))
    capacity = gp.Parameter(m, "capacity", domain=j, records=np.array(DATA["capacity"]))
    distance = gp.Parameter(m, "distance", domain=[i, j], records=np.array(DATA["distance"]))

    is_open = gp.Variable(m, "is_open", type="binary", domain=j)
    x = gp.Variable(m, "x", type="positive", domain=[i, j], description="units served from site")
    serve = gp.Equation(m, "serve", domain=i)
    serve[i] = gp.Sum(j, x[i, j]) == demand[i]
    limit = gp.Equation(m, "limit", domain=j)
    limit[j] = gp.Sum(i, x[i, j]) <= capacity[j] * is_open[j]
    link = gp.Equation(m, "link", domain=[i, j], description="strengthens the relaxation")
    link[i, j] = x[i, j] <= demand[i] * is_open[j]

    model = gp.Model(
        m,
        "facility_location",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(j, fixed[j] * is_open[j]) + gp.Sum([i, j], UNIT_COST * distance[i, j] * x[i, j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "open": [s for s, level in is_open.toDict().items() if level > 0.5],
    }


if __name__ == "__main__":
    print(solve())
