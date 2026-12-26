"""Shortest paths with predicted costs: least squares against SPO+ (R03_predict_then_optimize_with_spo.py).

A linear model predicts arc costs from features. It is fitted by least squares (scikit-learn upstream; the
coefficients are stored) and then trained with subgradients of the SPO+ loss, which needs one shortest path
LP per step. Data and coefficients of the upstream run are in data/r03.npz. The 2000 sequential LPs use one
frozen GAMSPy model; the paths of whole data sets are found with one LP that has a sample index.
"""

from pathlib import Path

import gamspy as gp
import numpy as np

GRID, EPOCHS = 5, 5
DATA = Path(__file__).resolve().parents[2] / "data" / "r03.npz"


def shortest_paths(samples):
    """LP for the paths from the first to the last node of the grid, one per sample."""
    cells = [(r, c) for r in range(GRID) for c in range(GRID)]
    arcs = [((r, c), (r, c + 1)) for r, c in cells if c < GRID - 1]
    arcs += [((r, c), (r + 1, c)) for r, c in cells if r < GRID - 1]
    m = gp.Container()
    s = gp.Set(m, "s", records=[f"s{k}" for k in range(samples)], description="samples")
    n = gp.Set(m, "n", records=[f"r{r}c{c}" for r, c in cells], description="nodes")
    a = gp.Set(m, "a", records=[f"a{k}" for k in range(len(arcs))], description="arcs")
    incidence = gp.Parameter(
        m,
        "incidence",
        domain=[n, a],
        records=[("r{}c{}".format(*tail), f"a{k}", 1) for k, (tail, _) in enumerate(arcs)]
        + [("r{}c{}".format(*head), f"a{k}", -1) for k, (_, head) in enumerate(arcs)],
    )
    cost = gp.Parameter(m, "cost", domain=[s, a])

    w = gp.Variable(m, "w", type="positive", domain=[s, a], description="arc is on the path")
    w.up[s, a] = 1
    flow = gp.Equation(m, "flow", domain=[s, n])
    flow[s, n] = (
        gp.Sum(a.where[incidence[n, a]], incidence[n, a] * w[s, a])
        == gp.Number(1).where[n.first] - gp.Number(1).where[n.last]
    )
    model = gp.Model(
        m,
        "paths",
        equations=[flow],
        problem="LP",
        sense="min",
        objective=gp.Sum([s, a], cost[s, a] * w[s, a]),
    )
    return model, cost, w


def solve_paths(costs):
    model, cost, w = shortest_paths(len(costs))
    cost.setRecords(costs)
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return w.toDense()


def regret(predicted, true):
    optimal = (true * solve_paths(true)).sum()
    return float(((true * solve_paths(predicted)).sum() - optimal) / optimal)


def train_spo(features, costs, coef, intercept):
    """Averaged subgradient descent on the SPO+ loss, started from the least squares fit."""
    optimal = solve_paths(costs)
    model, cost, w = shortest_paths(1)
    model.freeze(modifiables=[cost])
    coef, intercept = coef.copy(), intercept.copy()
    coef_sum, intercept_sum, count = np.zeros_like(coef), np.zeros_like(intercept), 0
    for epoch in range(EPOCHS):
        step = 0.005 / (1 + 0.5 * epoch)
        for i in np.random.default_rng(epoch).permutation(len(features)):
            predicted = coef @ features[i] + intercept
            cost.setRecords((2 * predicted - costs[i])[None])
            model.solve()
            assert model.status == gp.ModelStatus.OptimalGlobal
            gradient = 2 * (optimal[i] - w.toDense()[0])
            coef -= step * np.outer(gradient, features[i])
            intercept -= step * gradient
            if epoch >= 1:
                coef_sum += coef
                intercept_sum += intercept
                count += 1
    model.unfreeze()
    return coef_sum / count, intercept_sum / count


def solve():
    data = np.load(DATA)
    coef, intercept = data["ls_coef"], data["ls_intercept"]
    spo_coef, spo_intercept = train_spo(data["Xtr"], data["Ctr"], coef, intercept)
    return {
        "regret_two_stage": regret(data["Xte"] @ coef.T + intercept, data["Cte"]),
        "regret_spo": regret(data["Xte"] @ spo_coef.T + spo_intercept, data["Cte"]),
    }


if __name__ == "__main__":
    print(solve())
