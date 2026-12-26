"""Minimum variance portfolio and efficient frontier (M02_markowitz_portfolio_and_the_efficient_frontier.py)."""

import gamspy as gp
import numpy as np

ASSETS = ["Bonds", "BlueChip", "Tech", "EmergMkt", "Gold"]
MEAN = np.array([0.04, 0.08, 0.13, 0.11, 0.05])
VOLATILITY = np.array([0.05, 0.15, 0.28, 0.24, 0.16])
CORRELATION = np.array(
    [
        [1.0, 0.2, 0.1, 0.1, 0.3],
        [0.2, 1.0, 0.6, 0.5, 0.0],
        [0.1, 0.6, 1.0, 0.5, -0.1],
        [0.1, 0.5, 0.5, 1.0, 0.1],
        [0.3, 0.0, -0.1, 0.1, 1.0],
    ]
)


def solve():
    m = gp.Container()
    a = gp.Set(m, "a", records=ASSETS, description="assets")
    b = gp.Alias(m, "b", alias_with=a)
    mean = gp.Parameter(m, "mean", domain=a, records=MEAN)
    covariance = gp.Parameter(
        m,
        "covariance",
        domain=[a, b],
        records=np.outer(VOLATILITY, VOLATILITY) * CORRELATION,
    )
    target = gp.Parameter(m, "target", records=0.08, description="required expected return")

    w = gp.Variable(m, "w", type="positive", domain=a, description="weight")
    w.up[a] = 1
    budget = gp.Equation(m, "budget")
    budget[...] = gp.Sum(a, w[a]) == 1
    expected_return = gp.Equation(m, "expected_return")
    expected_return[...] = gp.Sum(a, mean[a] * w[a]) >= target

    model = gp.Model(
        m,
        "markowitz",
        equations=m.getEquations(),
        problem="QCP",
        sense="min",
        objective=gp.Sum([a, b], w[a] * covariance[a, b] * w[b]),
    )

    def minimum_risk(required):
        target[...] = required
        model.solve(solver="CONOPT")
        assert model.status == gp.ModelStatus.OptimalLocal  # the problem is convex
        return model.objective_value

    result = {"objective": minimum_risk(0.08), "weights": w.toDict()}
    result["frontier_volatility"] = [minimum_risk(float(r)) ** 0.5 for r in np.linspace(0.045, 0.13, 18)]
    return result


if __name__ == "__main__":
    print(solve())
