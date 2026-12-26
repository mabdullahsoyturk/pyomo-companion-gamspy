"""Line fitting by least squares (QP) and by least absolute deviations (LP) (M06_regression_as_optimization.py).

The data with four outliers were drawn with the upstream seed and are stored in data/m06.json.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "m06.json").read_text())


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=range(len(DATA["x"])), description="observations")
    x = gp.Parameter(m, "x", domain=i, records=np.array(DATA["x"]))
    y = gp.Parameter(m, "y", domain=i, records=np.array(DATA["y"]))

    a = gp.Variable(m, "a", description="intercept")
    b = gp.Variable(m, "b", description="slope")
    error = gp.Variable(m, "error", type="positive", domain=i, description="absolute residual")
    residual = y[i] - a - b * x[i]
    above = gp.Equation(m, "above", domain=i)
    above[i] = error[i] >= residual
    below = gp.Equation(m, "below", domain=i)
    below[i] = error[i] >= -residual

    l2 = gp.Model(
        m,
        "least_squares",
        equations=[],
        problem="QCP",
        sense="min",
        objective=gp.Sum(i, gp.math.sqr(residual)),
    )
    l1 = gp.Model(
        m,
        "least_deviations",
        equations=[above, below],
        problem="LP",
        sense="min",
        objective=gp.Sum(i, error[i]),
    )
    result = {}
    for name, model, solver, status in (
        ("l2", l2, "CONOPT", gp.ModelStatus.OptimalLocal),
        ("l1", l1, "CPLEX", gp.ModelStatus.OptimalGlobal),
    ):
        model.solve(solver=solver)
        assert model.status == status
        result[name] = {
            "objective": model.objective_value,
            "intercept": float(a.toValue()),
            "slope": float(b.toValue()),
        }
    return result


if __name__ == "__main__":
    print(solve())
