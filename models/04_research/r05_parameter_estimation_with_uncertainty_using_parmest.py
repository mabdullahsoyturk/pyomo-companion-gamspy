"""Nonlinear least squares with bootstrap intervals (R05_parameter_estimation_with_uncertainty_using_parmest.py).

Upstream uses parmest. Here the estimation NLP is written out and solved for the original data and for the
200 bootstrap resamples that parmest drew with seed 7 (stored in data/r05.json), always from the same
starting point. parmest minimizes half the mean squared error; the objective is reported on that scale.
Resamples without information on the rate have flat optima ("degenerate" fits), see the note in the oracle.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "r05.json").read_text())


def solve():
    observations = len(DATA["y"])
    m = gp.Container()
    i = gp.Set(m, "i", records=range(observations), description="observations")
    hour = gp.Parameter(m, "hour", domain=i, records=np.array(DATA["hour"], dtype=float))
    y = gp.Parameter(m, "y", domain=i, records=np.array(DATA["y"]))
    times = gp.Parameter(m, "times", domain=i, description="how often the observation is in the sample")

    asymptote = gp.Variable(m, "asymptote")
    rate = gp.Variable(m, "rate")
    prediction = gp.Variable(m, "prediction", domain=i)
    response = gp.Equation(m, "response", domain=i)
    response[i] = prediction[i] == asymptote * (1 - gp.math.exp(-rate * hour[i]))
    model = gp.Model(
        m,
        "estimation",
        equations=[response],
        problem="NLP",
        sense="min",
        objective=gp.Sum(i, times[i] * gp.math.sqr(y[i] - prediction[i])) / (2 * observations),
    )

    def estimate(sample):
        times.setRecords(np.bincount(sample, minlength=observations).astype(float))
        asymptote.l, rate.l = 15, 0.5
        prediction.l[i] = y[i]
        model.solve(solver="IPOPT")
        assert model.status == gp.ModelStatus.OptimalLocal
        return [float(asymptote.toValue()), float(rate.toValue())]

    theta = estimate(range(observations))
    objective = model.objective_value
    bootstrap = np.array([estimate(sample) for sample in DATA["samples"]])
    degenerate = (bootstrap[:, 1] > 3) | (bootstrap[:, 0] < 0)
    return {
        "objective": objective,
        "theta": dict(zip(["asymptote", "rate"], theta)),
        "ci_asymptote": np.quantile(bootstrap[:, 0], [0.025, 0.975]).tolist(),
        "ci_rate": np.quantile(bootstrap[:, 1], [0.025, 0.975]).tolist(),
        "degenerate": int(degenerate.sum()),
        "bootstrap": {str(k): row.tolist() for k, row in enumerate(bootstrap)},
    }


if __name__ == "__main__":
    result = solve()
    result.pop("bootstrap")
    print(result)
