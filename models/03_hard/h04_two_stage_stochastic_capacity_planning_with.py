"""Two-stage capacity planning with its VSS and EVPI (H04_two_stage_stochastic_capacity_planning_with.py)."""

import gamspy as gp

DEMAND = {"s1": 150, "s2": 200, "s3": 250, "s4": 400, "s5": 600}
CAPACITY_COST, PRODUCTION_COST, OUTSOURCING_COST, PRICE = 25, 30, 80, 100


def plan(demands, fixed_capacity=None):
    """Maximize the expected profit over equally likely demands; optionally with a given capacity."""
    m = gp.Container()
    s = gp.Set(m, "s", records=list(demands), description="scenarios")
    demand = gp.Parameter(m, "demand", domain=s, records=list(demands.items()))
    probability = 1 / len(demands)

    capacity = gp.Variable(m, "capacity", type="positive", description="first stage decision")
    if fixed_capacity is not None:
        capacity.fx = fixed_capacity
    produce = gp.Variable(m, "produce", type="positive", domain=s)
    outsource = gp.Variable(m, "outsource", type="positive", domain=s)
    limit = gp.Equation(m, "limit", domain=s)
    limit[s] = produce[s] <= capacity
    sales = gp.Equation(m, "sales", domain=s)
    sales[s] = produce[s] + outsource[s] <= demand[s]

    profit = PRICE * (produce[s] + outsource[s]) - PRODUCTION_COST * produce[s] - OUTSOURCING_COST * outsource[s]
    model = gp.Model(
        m,
        "capacity_planning",
        equations=m.getEquations(),
        problem="LP",
        sense="max",
        objective=-CAPACITY_COST * capacity + gp.Sum(s, probability * profit),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value, float(capacity.toValue())


def solve():
    rp, capacity = plan(DEMAND)
    _, ev_capacity = plan({"mean": sum(DEMAND.values()) / len(DEMAND)})
    eev, _ = plan(DEMAND, fixed_capacity=ev_capacity)
    ws = sum(plan({s: d})[0] for s, d in DEMAND.items()) / len(DEMAND)
    return {
        "objective": rp,
        "capacity": capacity,
        "ev_capacity": ev_capacity,
        "eev": eev,
        "ws": ws,
        "vss": rp - eev,
        "evpi": ws - rp,
    }


if __name__ == "__main__":
    print(solve())
