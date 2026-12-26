"""Cheapest diet meeting nutrient minimums with a cap on servings (E02_the_diet_problem.py)."""

import gamspy as gp
import pandas as pd

COST = {"Oats": 0.30, "Milk": 0.25, "Eggs": 0.40, "Rice": 0.20, "Lentils": 0.35}
CONTENT = pd.DataFrame(
    {
        "kcal": [150, 120, 155, 205, 230],
        "protein": [5, 8, 13, 4, 18],
        "calcium": [20, 300, 50, 10, 40],
    },
    index=list(COST),
)
REQUIRED = {"kcal": 2000, "protein": 55, "calcium": 800}
MAX_SERVINGS = 10


def solve():
    m = gp.Container()
    f = gp.Set(m, "f", records=list(COST), description="foods")
    n = gp.Set(m, "n", records=list(REQUIRED), description="nutrients")
    cost = gp.Parameter(m, "cost", domain=f, records=list(COST.items()))
    content = gp.Parameter(m, "content", domain=[f, n], records=CONTENT, uels_on_axes=True)
    required = gp.Parameter(m, "required", domain=n, records=list(REQUIRED.items()))

    servings = gp.Variable(m, "servings", type="positive", domain=f)
    nutrition = gp.Equation(m, "nutrition", domain=n)
    nutrition[n] = gp.Sum(f, content[f, n] * servings[f]) >= required[n]
    max_servings = gp.Equation(m, "max_servings")
    max_servings[...] = gp.Sum(f, servings[f]) <= MAX_SERVINGS

    model = gp.Model(
        m,
        "diet",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum(f, cost[f] * servings[f]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "servings": servings.toDict()}


if __name__ == "__main__":
    print(solve())
