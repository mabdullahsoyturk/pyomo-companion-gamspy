"""Ten-city travelling salesperson problem, MTZ form (H01_the_traveling_salesperson_problem_with_mtz.py).

The random city coordinates were drawn with the upstream seed and are stored in data/h01.json.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "h01.json").read_text())


def solve():
    xy = np.array(DATA["xy"])
    n = len(xy)
    m = gp.Container()
    i = gp.Set(m, "i", records=range(n), description="cities, the first one is the office")
    j = gp.Alias(m, "j", alias_with=i)
    arc = gp.Set(m, "arc", domain=[i, j])
    arc[i, j] = gp.Ord(i) != gp.Ord(j)
    distance = gp.Parameter(
        m,
        "distance",
        domain=[i, j],
        records=np.linalg.norm(xy[:, None] - xy[None], axis=2),
    )

    x = gp.Variable(m, "x", type="binary", domain=[i, j], description="travel from i to j")
    u = gp.Variable(m, "u", domain=i, description="position in the tour")
    u.lo[i] = 1
    u.up[i] = n - 1
    leave = gp.Equation(m, "leave", domain=i)
    leave[i] = gp.Sum(arc[i, j], x[i, j]) == 1
    enter = gp.Equation(m, "enter", domain=j)
    enter[j] = gp.Sum(arc[i, j], x[i, j]) == 1
    mtz = gp.Equation(m, "mtz", domain=[i, j])
    mtz[arc[i, j]].where[~i.first & ~j.first] = u[i] - u[j] + (n - 1) * x[i, j] <= n - 2

    model = gp.Model(
        m,
        "tsp",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(arc, distance[arc] * x[arc]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    successor = {a: b for (a, b), level in x.toDict().items() if level > 0.5}
    tour = ["0"]
    while successor[tour[-1]] != "0":
        tour.append(successor[tour[-1]])
    assert len(tour) == n
    return {"objective": model.objective_value, "tour": tour}


if __name__ == "__main__":
    print(solve())
