"""Single item lot sizing with setup costs and tight big-M values (M04_lot_sizing_with_setup_costs.py)."""

import gamspy as gp

DEMAND = [80, 120, 60, 150, 90, 40, 170, 110]
SETUP, HOLDING, CAPACITY = 500, 2, 300


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(1, len(DEMAND) + 1), description="weeks")
    tt = gp.Alias(m, "tt", alias_with=t)
    demand = gp.Parameter(m, "demand", domain=t, records=[(k + 1, d) for k, d in enumerate(DEMAND)])
    big_m = gp.Parameter(m, "big_m", domain=t, description="capacity or remaining demand")
    big_m[t] = gp.math.Min(CAPACITY, gp.Sum(tt.where[gp.Ord(tt) >= gp.Ord(t)], demand[tt]))

    produce = gp.Variable(m, "produce", type="positive", domain=t)
    stock = gp.Variable(m, "stock", type="positive", domain=t)
    setup = gp.Variable(m, "setup", type="binary", domain=t)
    balance = gp.Equation(m, "balance", domain=t)
    balance[t] = stock[t] == stock[t.lag(1)] + produce[t] - demand[t]
    switch = gp.Equation(m, "switch", domain=t)
    switch[t] = produce[t] <= big_m[t] * setup[t]

    model = gp.Model(
        m,
        "lot_sizing",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(t, SETUP * setup[t] + HOLDING * stock[t]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "setup": setup.toDict(),
        "produce": produce.toDict(),
    }


if __name__ == "__main__":
    print(solve())
