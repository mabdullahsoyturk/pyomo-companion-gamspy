"""Food basket with a learned acceptance constraint (R02_mixed_integer_optimization_with_constraint_learning.py).

Only the optimization models are translated. Upstream fits a logistic regression to a synthetic survey
with scikit-learn; the coefficients and the survey of that run are stored in data/r02.json. A bound on the
predicted probability is linear in the log-odds, and the trust region is the convex hull of the survey.
"""

import json
import math
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "r02.json").read_text())
FOODS = ["maize", "rice", "sorghum", "beans", "lentils", "oil", "sugar", "milk"]
REQUIRED = [("energy", 2100), ("protein", 52.5), ("fat", 40)]
MIN_ACCEPTANCE, MAX_GRAMS = 0.7, 600
USUAL = np.array([250, 100, 50, 60, 40, 30, 20, 10])
TASTE = np.array([1.0, 1.5, -2.5, 0.5, 0.3, 2.0, 1.0, 0.5])


def true_acceptance(grams):
    """The synthetic acceptance model from which the survey was drawn."""
    change = grams - USUAL
    logit = 1.0 + (TASTE * change / 100).sum() - 0.0001 * ((change / np.sqrt(USUAL / 50)) ** 2).sum()
    return 1 / (1 + math.exp(-logit))


def solve():
    m = gp.Container()
    f = gp.Set(m, "f", records=FOODS, description="foods")
    n = gp.Set(m, "n", records=[name for name, _ in REQUIRED], description="nutrients")
    i = gp.Set(m, "i", records=range(len(DATA["survey"])), description="surveyed baskets")
    price = gp.Parameter(m, "price", domain=f, records=np.array(DATA["cost"]), description="per kg")
    content = gp.Parameter(
        m,
        "content",
        domain=[n, f],
        records=np.array(DATA["nutrients"]),
        description="per 100 g",
    )
    required = gp.Parameter(m, "required", domain=n, records=REQUIRED)
    slope = gp.Parameter(
        m,
        "slope",
        domain=f,
        records=np.array(DATA["beta"]),
        description="log-odds per 100 g",
    )
    survey = gp.Parameter(m, "survey", domain=[i, f], records=np.array(DATA["survey"]))

    grams = gp.Variable(m, "grams", type="positive", domain=f)
    grams.up[f] = MAX_GRAMS
    share = gp.Variable(
        m,
        "share",
        type="positive",
        domain=i,
        description="convex combination of the survey",
    )
    nutrition = gp.Equation(m, "nutrition", domain=n)
    nutrition[n] = gp.Sum(f, content[n, f] * grams[f] / 100) >= required[n]
    log_odds = DATA["beta0"] + gp.Sum(f, slope[f] * grams[f] / 100)
    palatable = gp.Equation(m, "palatable")
    palatable[...] = log_odds >= math.log(MIN_ACCEPTANCE / (1 - MIN_ACCEPTANCE))
    convex = gp.Equation(m, "convex")
    convex[...] = gp.Sum(i, share[i]) == 1
    hull = gp.Equation(m, "hull", domain=f)
    hull[f] = grams[f] == gp.Sum(i, survey[i, f] * share[i])

    result = {}
    for name, equations in {
        "cost_only": [nutrition],
        "learned": [nutrition, palatable],
        "learned_trust": [nutrition, palatable, convex, hull],
    }.items():
        model = gp.Model(
            m,
            name,
            equations=equations,
            problem="LP",
            sense="min",
            objective=gp.Sum(f, price[f] * grams[f] / 1000),
        )
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        basket = np.array(list(grams.toDict().values()))
        result[name] = {
            "objective": model.objective_value,
            "grams": grams.toDict(),
            "acceptance_model": 1 / (1 + math.exp(-DATA["beta0"] - np.array(DATA["beta"]) @ basket / 100)),
            "acceptance_true": true_acceptance(basket),
        }
    return result


if __name__ == "__main__":
    print(solve())
