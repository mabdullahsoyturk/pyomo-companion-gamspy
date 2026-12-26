"""Bin packing of 14 parcels into trucks, with ordered bins against symmetry (M07_bin_packing.py)."""

import math

import gamspy as gp

WEIGHTS = [42, 63, 25, 18, 77, 51, 34, 29, 46, 12, 58, 38, 21, 66]
CAPACITY = 100


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(WEIGHTS)), description="parcels")
    b = gp.Set(m, "b", records=range(len(WEIGHTS)), description="trucks")
    weight = gp.Parameter(m, "weight", domain=i, records=list(enumerate(WEIGHTS)))

    used = gp.Variable(m, "used", type="binary", domain=b)
    x = gp.Variable(m, "x", type="binary", domain=[i, b])
    assign = gp.Equation(m, "assign", domain=i)
    assign[i] = gp.Sum(b, x[i, b]) == 1
    capacity = gp.Equation(m, "capacity", domain=b)
    capacity[b] = gp.Sum(i, weight[i] * x[i, b]) <= CAPACITY * used[b]
    order = gp.Equation(m, "order", domain=b, description="use trucks in order")
    order[b].where[~b.last] = used[b] >= used[b.lead(1)]

    model = gp.Model(
        m,
        "bin_packing",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(b, used[b]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    loads = {}
    for (item, truck), level in x.toDict().items():
        if level > 0.5:
            loads.setdefault(truck, []).append(WEIGHTS[int(item)])
    return {
        "objective": model.objective_value,
        "lower_bound": math.ceil(sum(WEIGHTS) / CAPACITY),
        "loads": loads,
    }


if __name__ == "__main__":
    print(solve())
