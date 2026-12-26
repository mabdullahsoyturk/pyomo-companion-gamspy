"""Bakery LP with shadow prices, reduced costs and a re-solve with one more oven hour (E10_shadow_prices.py)."""

import gamspy as gp
import pandas as pd

PROFIT = {"bread": 8, "cake": 14, "cookies": 10}
AVAILABLE = {"flour": 120, "sugar": 60, "oven": 40}
USE = pd.DataFrame([[5, 3, 2], [0.5, 3, 2], [1, 2, 1.5]], index=list(AVAILABLE), columns=list(PROFIT))


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=list(PROFIT), description="products")
    r = gp.Set(m, "r", records=list(AVAILABLE), description="resources")
    profit = gp.Parameter(m, "profit", domain=p, records=list(PROFIT.items()))
    available = gp.Parameter(m, "available", domain=r, records=list(AVAILABLE.items()))
    use = gp.Parameter(m, "use", domain=[r, p], records=USE, uels_on_axes=True)

    make = gp.Variable(m, "make", type="positive", domain=p, description="batches")
    capacity = gp.Equation(m, "capacity", domain=r)
    capacity[r] = gp.Sum(p, use[r, p] * make[p]) <= available[r]

    model = gp.Model(
        m,
        "bakery",
        equations=[capacity],
        problem="LP",
        sense="max",
        objective=gp.Sum(p, profit[p] * make[p]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    result = {
        "objective": model.objective_value,
        "make": make.toDict(),
        "reduced_cost": dict(zip(PROFIT, make.records["marginal"].tolist())),
        "shadow_price": dict(zip(AVAILABLE, capacity.records["marginal"].tolist())),
    }

    available["oven"] = AVAILABLE["oven"] + 1
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    result["objective_41_oven_hours"] = model.objective_value
    return result


if __name__ == "__main__":
    print(solve())
