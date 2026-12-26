"""Day-ahead bids of a wind farm with a battery (R07_stochastic_day_ahead_bidding_of_a.py).

Upstream draws prices, five scenario sets and 40 test days at random; the values of that run are stored
in data/r07.json. The bids of each scenario set are evaluated on the test days.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "r07.json").read_text())
WIND_CAPACITY, STORAGE_POWER, STORAGE_ENERGY, EFFICIENCY, PENALTY = (
    100,
    12.5,
    25,
    0.91,
    1.5,
)


def bid(wind_scenarios, bids=None):
    """Expected profit and bids for equally likely wind scenarios; optionally evaluate given bids."""
    m = gp.Container()
    t = gp.Set(m, "t", records=range(24), description="hours")
    s = gp.Set(
        m,
        "s",
        records=[f"s{k}" for k in range(len(wind_scenarios))],
        description="scenarios",
    )
    price = gp.Parameter(m, "price", domain=t, records=np.array(DATA["price"]))
    wind = gp.Parameter(m, "wind", domain=[s, t], records=np.array(wind_scenarios))

    sold = gp.Variable(m, "sold", type="positive", domain=t, description="day-ahead bid, first stage")
    sold.up[t] = WIND_CAPACITY
    if bids is not None:
        sold.fx[t] = gp.Parameter(m, "bids", domain=t, records=np.array(bids))[t]
    charge = gp.Variable(m, "charge", type="positive", domain=[s, t])
    charge.up[s, t] = gp.math.Min(STORAGE_POWER, wind[s, t])
    discharge = gp.Variable(m, "discharge", type="positive", domain=[s, t])
    discharge.up[s, t] = STORAGE_POWER
    energy = gp.Variable(m, "energy", type="positive", domain=[s, t])
    energy.up[s, t] = STORAGE_ENERGY
    energy.fx[s, t].where[t.last] = STORAGE_ENERGY / 2
    short = gp.Variable(
        m,
        "short",
        type="positive",
        domain=[s, t],
        description="energy missing from the bid",
    )

    storage = gp.Equation(m, "storage", domain=[s, t])
    storage[s, t] = (
        energy[s, t]
        == gp.Number(STORAGE_ENERGY / 2).where[t.first]
        + energy[s, t.lag(1)]
        + EFFICIENCY * charge[s, t]
        - discharge[s, t] / EFFICIENCY
    )
    imbalance = gp.Equation(m, "imbalance", domain=[s, t])
    imbalance[s, t] = short[s, t] >= sold[t] - (wind[s, t] - charge[s, t] + discharge[s, t])

    model = gp.Model(
        m,
        "bidding",
        equations=m.getEquations(),
        problem="LP",
        sense="max",
        objective=gp.Sum(t, price[t] * sold[t])
        - PENALTY * gp.Sum([s, t], gp.math.abs(price[t]) * short[s, t]) / len(wind_scenarios),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value, list(sold.toDict().values())


def solve():
    tests = DATA["tests"]
    result = {
        "perfect": sum(bid([wind])[0] for wind in tests) / len(tests),
        "expected": {},
        "actual": {},
    }
    for name, scenarios in DATA["scenarios"].items():
        result["expected"][name], bids = bid(scenarios)
        result["actual"][name], _ = bid(tests, bids=bids)
    return result


if __name__ == "__main__":
    print(solve())
