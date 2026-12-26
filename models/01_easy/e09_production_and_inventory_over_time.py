"""Production and inventory plan over four months (E09_production_and_inventory_over_time.py)."""

import gamspy as gp

DEMAND = {"Jan": 300, "Feb": 350, "Mar": 450, "Apr": 500}
UNIT_COST = {"Jan": 10, "Feb": 11, "Mar": 13, "Apr": 14}
HOLDING, CAPACITY, INITIAL = 2, 400, 50


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=list(DEMAND), description="months")
    demand = gp.Parameter(m, "demand", domain=t, records=list(DEMAND.items()))
    unit_cost = gp.Parameter(m, "unit_cost", domain=t, records=list(UNIT_COST.items()))

    produce = gp.Variable(m, "produce", type="positive", domain=t)
    produce.up[t] = CAPACITY
    stock = gp.Variable(
        m,
        "stock",
        type="positive",
        domain=t,
        description="inventory at the end of the month",
    )
    balance = gp.Equation(m, "balance", domain=t)
    balance[t] = stock[t] == gp.Number(INITIAL).where[t.first] + stock[t.lag(1)] + produce[t] - demand[t]

    model = gp.Model(
        m,
        "inventory",
        equations=[balance],
        problem="LP",
        sense="min",
        objective=gp.Sum(t, unit_cost[t] * produce[t] + HOLDING * stock[t]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "produce": produce.toDict(),
        "stock": stock.toDict(),
    }


if __name__ == "__main__":
    print(solve())
