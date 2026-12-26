"""Battery arbitrage with a cost for degradation (R08_battery_arbitrage_with_degradation_costs.py).

The random prices were drawn with the upstream seed and are stored in data/r08.json.
"""

import json
from pathlib import Path

import gamspy as gp
import numpy as np

DATA = json.loads((Path(__file__).resolve().parents[2] / "data" / "r08.json").read_text())
EFFICIENCY, START = 0.95, 1.0
REPLACEMENT_COSTS = [0, 50, 100, 150, 200, 300]  # EUR per kWh
CYCLE_LIFE, DEPTH = 5000, 0.8


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(len(DATA["price"])), description="hours")
    price = gp.Parameter(m, "price", domain=t, records=np.array(DATA["price"]))
    degradation = gp.Parameter(m, "degradation", description="EUR per MWh discharged")

    charge = gp.Variable(m, "charge", type="positive", domain=t)
    charge.up[t] = 1
    discharge = gp.Variable(m, "discharge", type="positive", domain=t)
    discharge.up[t] = 1
    energy = gp.Variable(m, "energy", domain=t)
    energy.lo[t], energy.up[t] = 0.2, 1.8
    energy.fx[t].where[t.last] = START
    balance = gp.Equation(m, "balance", domain=t)
    balance[t] = (
        energy[t]
        == gp.Number(START).where[t.first] + energy[t.lag(1)] + EFFICIENCY * charge[t] - discharge[t] / EFFICIENCY
    )

    model = gp.Model(
        m,
        "arbitrage",
        equations=[balance],
        problem="LP",
        sense="max",
        objective=gp.Sum(t, price[t] * (discharge[t] - charge[t]) - degradation * discharge[t]),
    )
    result = {}
    for replacement in REPLACEMENT_COSTS:
        cost = replacement * 1000 / (CYCLE_LIFE * DEPTH)
        degradation[...] = cost
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        throughput = sum(discharge.toDict().values())
        if replacement == 0:  # schedule that ignores degradation
            blind_revenue, blind_throughput = model.objective_value, throughput
        result[str(replacement)] = {
            "objective": model.objective_value,
            "throughput": throughput,
            "blind_true_net": blind_revenue - cost * blind_throughput,
        }
    return result


if __name__ == "__main__":
    print(solve())
