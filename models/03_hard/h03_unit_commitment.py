"""Unit commitment of three units over 24 hours with ramping, reserve and minimum up times (H03_unit_commitment.py)."""

import gamspy as gp
import pandas as pd

DEMAND = [310, 290, 280, 285, 300, 360, 450, 540, 600, 630, 650, 660]
DEMAND += [655, 640, 620, 610, 630, 690, 700, 670, 600, 500, 420, 350]
UNITS = pd.DataFrame(
    {
        "Coal": {
            "pmin": 150,
            "pmax": 400,
            "cost": 20,
            "startup": 2000,
            "ramp": 100,
            "min_up": 6,
            "u0": 1,
            "p0": 250,
        },
        "GasCC": {
            "pmin": 80,
            "pmax": 250,
            "cost": 35,
            "startup": 800,
            "ramp": 150,
            "min_up": 3,
            "u0": 0,
            "p0": 0,
        },
        "Peaker": {
            "pmin": 20,
            "pmax": 150,
            "cost": 70,
            "startup": 100,
            "ramp": 150,
            "min_up": 1,
            "u0": 0,
            "p0": 0,
        },
    }
).T
RESERVE = 1.1


def solve():
    m = gp.Container()
    t = gp.Set(m, "t", records=range(1, 25), description="hours")
    tt = gp.Alias(m, "tt", alias_with=t)
    g = gp.Set(m, "g", records=list(UNITS.index), description="units")
    a = gp.Set(m, "a", records=list(UNITS.columns), description="unit attributes")
    unit = gp.Parameter(m, "unit", domain=[g, a], records=UNITS, uels_on_axes=True)
    demand = gp.Parameter(m, "demand", domain=t, records=[(h + 1, d) for h, d in enumerate(DEMAND)])

    on = gp.Variable(m, "on", type="binary", domain=[g, t])
    start = gp.Variable(m, "start", type="binary", domain=[g, t])
    power = gp.Variable(m, "power", type="positive", domain=[g, t])
    on_before = unit[g, "u0"].where[t.first] + on[g, t.lag(1)]
    power_before = unit[g, "p0"].where[t.first] + power[g, t.lag(1)]

    balance = gp.Equation(m, "balance", domain=t)
    balance[t] = gp.Sum(g, power[g, t]) == demand[t]
    reserve = gp.Equation(m, "reserve", domain=t)
    reserve[t] = gp.Sum(g, unit[g, "pmax"] * on[g, t]) >= RESERVE * demand[t]
    min_power = gp.Equation(m, "min_power", domain=[g, t])
    min_power[g, t] = power[g, t] >= unit[g, "pmin"] * on[g, t]
    max_power = gp.Equation(m, "max_power", domain=[g, t])
    max_power[g, t] = power[g, t] <= unit[g, "pmax"] * on[g, t]
    startup = gp.Equation(m, "startup", domain=[g, t])
    startup[g, t] = start[g, t] >= on[g, t] - on_before
    ramp_up = gp.Equation(m, "ramp_up", domain=[g, t])
    ramp_up[g, t] = power[g, t] - power_before <= unit[g, "ramp"] + unit[g, "pmax"] * (1 - on_before)
    ramp_down = gp.Equation(m, "ramp_down", domain=[g, t])
    ramp_down[g, t] = power_before - power[g, t] <= unit[g, "ramp"] + unit[g, "pmax"] * (1 - on[g, t])
    min_up = gp.Equation(m, "min_up", domain=[g, t])
    window = (gp.Ord(tt) <= gp.Ord(t)) & (gp.Ord(tt) > gp.Ord(t) - unit[g, "min_up"])
    min_up[g, t] = gp.Sum(tt.where[window], start[g, tt]) <= on[g, t]

    model = gp.Model(
        m,
        "unit_commitment",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum([g, t], unit[g, "cost"] * power[g, t] + unit[g, "startup"] * start[g, t]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    schedule = on.toDict()
    return {
        "objective": model.objective_value,
        "schedule": {u: "".join(str(round(schedule[u, str(h)])) for h in range(1, 25)) for u in UNITS.index},
    }


if __name__ == "__main__":
    print(solve())
