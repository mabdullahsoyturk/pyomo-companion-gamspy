"""Shift starts covering six periods of a day, each shift spanning two periods (E08_staff_shift_scheduling.py)."""

import gamspy as gp

NEED = {1: 4, 2: 8, 3: 10, 4: 7, 5: 12, 6: 4}


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=list(NEED), description="periods, cyclic")
    need = gp.Parameter(m, "need", domain=t, records=list(NEED.items()))

    x = gp.Variable(m, "x", type="integer", domain=t, description="staff starting in the period")
    cover = gp.Equation(m, "cover", domain=t)
    cover[t] = x[t] + x[t.lag(1, "circular")] >= need[t]

    model = gp.Model(
        m,
        "shifts",
        equations=[cover],
        problem="MIP",
        sense="min",
        objective=gp.Sum(t, x[t]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "starts": x.toDict()}


if __name__ == "__main__":
    print(solve())
