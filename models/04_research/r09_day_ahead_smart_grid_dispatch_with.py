"""Microgrid dispatch with a battery and three electric cars (R09_day_ahead_smart_grid_dispatch_with.py).

The model is a MIP; upstream solves it with Bonmin, here CPLEX is used.
"""

import gamspy as gp
import numpy as np

HOURS = np.arange(24)
SOLAR = np.clip(120 * np.sin((HOURS - 6) / 13 * np.pi), 0, None)
WIND = 30 + 20 * np.cos(HOURS / 24 * 2 * np.pi)
LOAD = 70 + 40 * np.exp(-((HOURS - 19) ** 2) / 6) + 25 * np.exp(-((HOURS - 8) ** 2) / 4)
CARS = {
    "EV1": (8, 17, 20),
    "EV2": (9, 18, 30),
    "EV3": (18, 23, 25),
}  # arrival, departure, initial energy
BATTERY_POWER, BATTERY_START, BATTERY_EFFICIENCY = 50, 100, 0.95
CAR_POWER, CAR_ENERGY, CAR_EFFICIENCY, CAR_TARGET = 11, 60, 0.92, 0.8


def dispatch(vehicle_to_grid):
    m = gp.Container()
    t = gp.Set(m, "t", records=range(24), description="hours")
    c = gp.Set(m, "c", records=list(CARS), description="cars")
    parked = gp.Set(
        m,
        "parked",
        domain=[c, t],
        records=[(k, h) for k, (arrive, leave, _) in CARS.items() for h in range(arrive, leave)],
    )
    last_hour = gp.Set(
        m,
        "last_hour",
        domain=[c, t],
        records=[(k, leave - 1) for k, (_, leave, _) in CARS.items()],
    )
    renewable = gp.Parameter(m, "renewable", domain=t, records=SOLAR + WIND)
    load = gp.Parameter(m, "load", domain=t, records=LOAD)
    initial = gp.Parameter(m, "initial", domain=c, records=[(k, e) for k, (_, _, e) in CARS.items()])

    grid = gp.Variable(m, "grid", type="positive", domain=t, description="import")
    curtailed = gp.Variable(m, "curtailed", type="positive", domain=t)
    curtailed.up[t] = renewable[t]
    charge = gp.Variable(m, "charge", type="positive", domain=t, description="battery")
    discharge = gp.Variable(m, "discharge", type="positive", domain=t)
    energy = gp.Variable(m, "energy", domain=t)
    energy.lo[t], energy.up[t] = 20, 200
    charging = gp.Variable(m, "charging", type="binary", domain=t)
    car_charge = gp.Variable(m, "car_charge", type="positive", domain=[c, t])
    car_charge.up[c, t] = gp.Number(CAR_POWER).where[parked[c, t]]
    car_discharge = gp.Variable(m, "car_discharge", type="positive", domain=[c, t])
    car_discharge.up[c, t] = gp.Number(CAR_POWER).where[parked[c, t]] if vehicle_to_grid else 0
    car_energy = gp.Variable(m, "car_energy", type="positive", domain=[c, t])
    car_energy.up[c, t] = CAR_ENERGY
    car_charging = gp.Variable(m, "car_charging", type="binary", domain=[c, t])

    balance = gp.Equation(m, "balance", domain=t)
    balance[t] = (
        renewable[t] + grid[t] + discharge[t] + gp.Sum(c, car_discharge[c, t])
        == load[t] + charge[t] + gp.Sum(c, car_charge[c, t]) + curtailed[t]
    )
    storage = gp.Equation(m, "storage", domain=t)
    storage[t] = (
        energy[t]
        == gp.Number(BATTERY_START).where[t.first]
        + energy[t.lag(1)]
        + BATTERY_EFFICIENCY * charge[t]
        - discharge[t] / BATTERY_EFFICIENCY
    )
    final = gp.Equation(m, "final", domain=t)
    final[t].where[t.last] = energy[t] >= BATTERY_START
    charge_mode = gp.Equation(m, "charge_mode", domain=t)
    charge_mode[t] = charge[t] <= BATTERY_POWER * charging[t]
    discharge_mode = gp.Equation(m, "discharge_mode", domain=t)
    discharge_mode[t] = discharge[t] <= BATTERY_POWER * (1 - charging[t])
    car_storage = gp.Equation(m, "car_storage", domain=[c, t])
    car_storage[c, t] = (
        car_energy[c, t]
        == initial[c].where[t.first]
        + car_energy[c, t.lag(1)]
        + CAR_EFFICIENCY * car_charge[c, t]
        - car_discharge[c, t] / CAR_EFFICIENCY
    )
    car_charge_mode = gp.Equation(m, "car_charge_mode", domain=[c, t])
    car_charge_mode[c, t] = car_charge[c, t] <= CAR_POWER * car_charging[c, t]
    car_discharge_mode = gp.Equation(m, "car_discharge_mode", domain=[c, t])
    car_discharge_mode[c, t] = car_discharge[c, t] <= CAR_POWER * (1 - car_charging[c, t])
    ready = gp.Equation(m, "ready", domain=[c, t], description="energy at departure")
    ready[last_hour[c, t]] = car_energy[c, t] >= CAR_TARGET * CAR_ENERGY

    model = gp.Model(
        m,
        "microgrid",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(t, grid[t]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "curtailed": sum(curtailed.toDict().values()),
    }


def solve():
    return {"smart_charging": dispatch(False), "v2g": dispatch(True)}


if __name__ == "__main__":
    print(solve())
