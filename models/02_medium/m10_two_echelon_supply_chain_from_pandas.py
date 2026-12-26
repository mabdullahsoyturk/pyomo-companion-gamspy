"""Two-echelon supply chain with data from data frames (M10_two_echelon_supply_chain_from_pandas.py)."""

import gamspy as gp
import pandas as pd

PLANTS = pd.DataFrame({"plant": ["P1", "P2"], "capacity": [900, 700], "production_cost": [5.0, 4.5]})
CENTRES = pd.DataFrame(
    {
        "dc": ["D1", "D2", "D3"],
        "fixed": [3000, 2500, 2800],
        "throughput": [800, 600, 700],
    }
)
CUSTOMERS = pd.DataFrame({"customer": ["K1", "K2", "K3", "K4", "K5"], "demand": [200, 300, 250, 180, 270]})
INBOUND = pd.DataFrame(
    [
        ("P1", "D1", 2.0),
        ("P1", "D2", 3.5),
        ("P1", "D3", 4.0),
        ("P2", "D1", 3.0),
        ("P2", "D2", 1.5),
        ("P2", "D3", 2.5),
    ],
    columns=["plant", "dc", "cost"],
)
OUTBOUND = pd.DataFrame(
    [
        ("D1", "K1", 1.0),
        ("D1", "K2", 2.0),
        ("D1", "K3", 3.5),
        ("D2", "K2", 1.5),
        ("D2", "K3", 1.0),
        ("D2", "K4", 2.5),
        ("D3", "K3", 2.0),
        ("D3", "K4", 1.0),
        ("D3", "K5", 1.2),
        ("D1", "K5", 4.0),
    ],
    columns=["dc", "customer", "cost"],
)


def solve():
    m = gp.Container()
    p = gp.Set(m, "p", records=PLANTS["plant"], description="plants")
    d = gp.Set(m, "d", records=CENTRES["dc"], description="distribution centres")
    k = gp.Set(m, "k", records=CUSTOMERS["customer"], description="customers")
    inbound = gp.Set(m, "inbound", domain=[p, d], records=INBOUND[["plant", "dc"]])
    outbound = gp.Set(m, "outbound", domain=[d, k], records=OUTBOUND[["dc", "customer"]])
    capacity = gp.Parameter(m, "capacity", domain=p, records=PLANTS[["plant", "capacity"]])
    production_cost = gp.Parameter(m, "production_cost", domain=p, records=PLANTS[["plant", "production_cost"]])
    fixed = gp.Parameter(m, "fixed", domain=d, records=CENTRES[["dc", "fixed"]])
    throughput = gp.Parameter(m, "throughput", domain=d, records=CENTRES[["dc", "throughput"]])
    demand = gp.Parameter(m, "demand", domain=k, records=CUSTOMERS)
    cost_in = gp.Parameter(m, "cost_in", domain=[p, d], records=INBOUND)
    cost_out = gp.Parameter(m, "cost_out", domain=[d, k], records=OUTBOUND)

    f = gp.Variable(
        m,
        "f",
        type="positive",
        domain=[p, d],
        description="plant to distribution centre",
    )
    g = gp.Variable(
        m,
        "g",
        type="positive",
        domain=[d, k],
        description="distribution centre to customer",
    )
    is_open = gp.Variable(m, "is_open", type="binary", domain=d)
    plant_capacity = gp.Equation(m, "plant_capacity", domain=p)
    plant_capacity[p] = gp.Sum(inbound[p, d], f[p, d]) <= capacity[p]
    conserve = gp.Equation(m, "conserve", domain=d)
    conserve[d] = gp.Sum(inbound[p, d], f[p, d]) == gp.Sum(outbound[d, k], g[d, k])
    centre_capacity = gp.Equation(m, "centre_capacity", domain=d)
    centre_capacity[d] = gp.Sum(outbound[d, k], g[d, k]) <= throughput[d] * is_open[d]
    meet_demand = gp.Equation(m, "meet_demand", domain=k)
    meet_demand[k] = gp.Sum(outbound[d, k], g[d, k]) == demand[k]

    model = gp.Model(
        m,
        "supply_chain",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(inbound[p, d], (production_cost[p] + cost_in[p, d]) * f[p, d])
        + gp.Sum(outbound[d, k], cost_out[d, k] * g[d, k])
        + gp.Sum(d, fixed[d] * is_open[d]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "open": [c for c, level in is_open.toDict().items() if level > 0.5],
        "outbound": {lane: units for lane, units in g.toDict().items() if units > 1e-6},
    }


if __name__ == "__main__":
    print(solve())
