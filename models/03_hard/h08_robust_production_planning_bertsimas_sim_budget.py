"""Robust production plan with an uncertainty budget (H08_robust_production_planning_bertsimas_sim_budget.py).

As upstream, every plan is tested on 20000 random consumption matrices. They are drawn with NumPy
and the upstream seed instead of being stored.
"""

import gamspy as gp
import numpy as np

PROFIT = np.array([12, 15, 10, 18])
USE = np.array([[2.0, 3.0, 1.5, 4.0], [1.0, 2.0, 2.5, 1.5], [3.0, 1.0, 2.0, 2.5]])
AVAILABLE = np.array([100, 80, 110])
DEVIATION = 0.15


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=[f"x{k}" for k in range(1, 5)], description="products")
    i = gp.Set(m, "i", records=[f"r{k}" for k in range(1, 4)], description="resources")
    profit = gp.Parameter(m, "profit", domain=j, records=PROFIT)
    use = gp.Parameter(m, "use", domain=[i, j], records=USE)
    available = gp.Parameter(m, "available", domain=i, records=AVAILABLE)
    gamma = gp.Parameter(m, "gamma", description="number of coefficients that may deviate per resource")

    x = gp.Variable(m, "x", type="positive", domain=j)
    z = gp.Variable(m, "z", type="positive", domain=i, description="dual of the budget")
    p = gp.Variable(
        m,
        "p",
        type="positive",
        domain=[i, j],
        description="duals of the deviation bounds",
    )
    robust = gp.Equation(m, "robust", domain=i)
    robust[i] = gp.Sum(j, use[i, j] * x[j]) + gamma * z[i] + gp.Sum(j, p[i, j]) <= available[i]
    protection = gp.Equation(m, "protection", domain=[i, j])
    protection[i, j] = z[i] + p[i, j] >= DEVIATION * use[i, j] * x[j]
    model = gp.Model(
        m,
        "robust_plan",
        equations=m.getEquations(),
        problem="LP",
        sense="max",
        objective=gp.Sum(j, profit[j] * x[j]),
    )

    rng = np.random.default_rng(0)
    shape = (20000, 3, 4)
    scenarios = USE[None] * (1 + DEVIATION * rng.uniform(0, 1, shape) * (rng.uniform(0, 1, shape) < 0.5))
    result = {}
    for budget in range(5):
        gamma[...] = budget
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        plan = list(x.toDict().values())
        violated = (scenarios @ np.array(plan) > AVAILABLE + 1e-9).any(axis=1)
        result[str(budget)] = {
            "objective": model.objective_value,
            "plan": plan,
            "violation_rate": float(violated.mean()),
        }
    return result


if __name__ == "__main__":
    print(solve())
