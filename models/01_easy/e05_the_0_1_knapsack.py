"""Equipment selection under a budget, a 0-1 knapsack (E05_the_0_1_knapsack.py)."""

import gamspy as gp

COST = {
    "GPU": 3000,
    "Sensor": 1200,
    "Laptop": 1800,
    "Printer": 600,
    "Drone": 2500,
    "Microscope": 4000,
    "Server": 3500,
    "Camera": 900,
}
VALUE = {
    "GPU": 9,
    "Sensor": 4,
    "Laptop": 5,
    "Printer": 2,
    "Drone": 6,
    "Microscope": 8,
    "Server": 7,
    "Camera": 3,
}
BUDGET = 10_000


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(COST), description="items")
    cost = gp.Parameter(m, "cost", domain=i, records=list(COST.items()))
    value = gp.Parameter(m, "value", domain=i, records=list(VALUE.items()))

    pick = gp.Variable(m, "pick", type="binary", domain=i)
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(i, cost[i] * pick[i]) <= BUDGET

    model = gp.Model(
        m,
        "knapsack",
        equations=[budget],
        problem="MIP",
        sense="max",
        objective=gp.Sum(i, value[i] * pick[i]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "chosen": [k for k, level in pick.toDict().items() if level > 0.5],
    }


if __name__ == "__main__":
    print(solve())
