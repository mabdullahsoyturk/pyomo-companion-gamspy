"""Two-product furniture LP with carpentry and painting hours (E01_the_furniture_workshop.py)."""

import gamspy as gp


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=["table", "chair"], description="products")
    r = gp.Set(m, "r", records=["carpentry", "painting"], description="resources")
    profit = gp.Parameter(m, "profit", domain=p, records=[("table", 70), ("chair", 50)])
    available = gp.Parameter(m, "available", domain=r, records=[("carpentry", 240), ("painting", 100)])
    use = gp.Parameter(
        m,
        "use",
        domain=[r, p],
        records=[
            ("carpentry", "table", 4),
            ("carpentry", "chair", 3),
            ("painting", "table", 2),
            ("painting", "chair", 1),
        ],
        description="hours per unit",
    )

    make = gp.Variable(m, "make", type="positive", domain=p)
    capacity = gp.Equation(m, "capacity", domain=r)
    capacity[r] = gp.Sum(p, use[r, p] * make[p]) <= available[r]

    model = gp.Model(
        m,
        "workshop",
        equations=m.getEquations(),
        problem="LP",
        sense="max",
        objective=gp.Sum(p, profit[p] * make[p]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "make": make.toDict()}


if __name__ == "__main__":
    print(solve())
