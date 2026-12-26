"""Maximize the output of a trained ReLU network with a MIP (R01_optimizing_over_a_trained_neural_network.py).

Only the optimization model is translated. Upstream trains the 2-25-25-1 network with scikit-learn on
synthetic data; the weights of that run are stored in data/r01.json. Every ReLU gets the big-M encoding
with bounds from interval arithmetic, as upstream.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "r01.json").read_text())
LOWER, UPPER = -3.0, 3.0


def solve():
    weights = [np.array(w) for w in DATA["weights"]]
    biases = [np.array(b) for b in DATA["biases"]]
    hidden = len(weights) - 1

    # interval bounds of the hidden nodes before activation
    lo, hi = np.full(weights[0].shape[1], LOWER), np.full(weights[0].shape[1], UPPER)
    bounds = []
    for w, b in zip(weights[:hidden], biases):
        positive, negative = np.clip(w, 0, None), np.clip(w, None, 0)
        low, up = positive @ lo + negative @ hi + b, positive @ hi + negative @ lo + b
        bounds.append((low, up))
        lo, hi = np.maximum(low, 0), np.maximum(up, 0)

    m = gp.Container()
    k = gp.Set(
        m,
        "k",
        records=["input", *(f"layer{n + 1}" for n in range(hidden)), "output"],
        description="layers",
    )
    size = max(w.shape[0] for w in weights)
    n = gp.Set(m, "n", records=[f"n{j}" for j in range(size)], description="nodes of a layer")
    p = gp.Alias(m, "p", alias_with=n)
    names = k.toList()
    node = gp.Set(
        m,
        "node",
        domain=[k, n],
        records=[(names[q + 1], f"n{j}") for q in range(hidden) for j in range(len(biases[q]))],
    )
    weight = gp.Parameter(
        m,
        "weight",
        domain=[k, n, p],
        records=[
            (names[q + 1], f"n{j}", f"n{i}", value)
            for q, w in enumerate(weights)
            for (j, i), value in np.ndenumerate(w)
        ],
    )
    bias = gp.Parameter(
        m,
        "bias",
        domain=[k, n],
        records=[(names[q + 1], f"n{j}", v) for q, b in enumerate(biases) for j, v in enumerate(b)],
    )
    low = gp.Parameter(
        m,
        "low",
        domain=[k, n],
        records=[(names[q + 1], f"n{j}", v) for q in range(hidden) for j, v in enumerate(bounds[q][0])],
    )
    up = gp.Parameter(
        m,
        "up",
        domain=[k, n],
        records=[(names[q + 1], f"n{j}", v) for q in range(hidden) for j, v in enumerate(bounds[q][1])],
    )
    idle = gp.Set(m, "idle", domain=[k, n], description="nodes that are never active")
    idle[node] = up[node] <= 0
    linear = gp.Set(m, "linear", domain=[k, n], description="nodes that are always active")
    linear[node] = low[node] >= 0
    free = gp.Set(m, "undecided", domain=[k, n], description="nodes that need a binary variable")
    free[node] = (up[node] > 0) & (low[node] < 0)

    h = gp.Variable(
        m,
        "h",
        domain=[k, n],
        description="output of a node; settings in the input layer",
    )
    h.lo["input", n], h.up["input", n] = LOWER, UPPER
    h.lo[node] = 0
    h.up[node] = gp.math.Max(up[node], 0)
    z = gp.Variable(m, "z", domain=[k, n], description="value before activation")
    z.lo[node] = low[node]
    z.up[node] = up[node]
    active = gp.Variable(m, "active", type="binary", domain=[k, n])

    combine = gp.Equation(m, "combine", domain=[k, n])
    combine[node[k, n]] = z[k, n] == gp.Sum(p.where[weight[k, n, p]], weight[k, n, p] * h[k.lag(1), p]) + bias[k, n]
    always_off = gp.Equation(m, "always_off", domain=[k, n])
    always_off[idle] = h[idle] == 0
    always_on = gp.Equation(m, "always_on", domain=[k, n])
    always_on[linear] = h[linear] == z[linear]
    relu_1 = gp.Equation(m, "relu_1", domain=[k, n])
    relu_1[free] = h[free] >= z[free]
    relu_2 = gp.Equation(m, "relu_2", domain=[k, n])
    relu_2[free] = h[free] <= z[free] - low[free] * (1 - active[free])
    relu_3 = gp.Equation(m, "relu_3", domain=[k, n])
    relu_3[free] = h[free] <= up[free] * active[free]

    last = names[hidden]
    model = gp.Model(
        m,
        "network",
        equations=m.getEquations(),
        problem="MIP",
        sense="max",
        objective=gp.Sum(p, weight["output", "n0", p] * h[last, p]) + bias["output", "n0"],
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    levels = h.toDict()
    return {
        "objective": model.objective_value,
        "x": [levels["input", "n0"], levels["input", "n1"]],
        "free_binaries": len(free),
    }


if __name__ == "__main__":
    print(solve())
