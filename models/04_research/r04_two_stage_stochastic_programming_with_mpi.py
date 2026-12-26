"""Farmer's crop planning as a two-stage stochastic LP (R04_two_stage_stochastic_programming_with_mpi.py).

Upstream builds the extensive form with mpi-sppy from one model per scenario. Here the scenario is an
index and the first stage variables are shared, so the extensive form is written directly.
"""

import gamspy as gp
import pandas as pd

CROPS = pd.DataFrame(
    {
        "yield": [2.5, 3.0, 20.0],
        "plant": [150, 230, 260],
        "sell": [170, 150, 36],
        "buy": [238, 210, 0],
        "required": [200, 240, 0],
    },
    index=["wheat", "corn", "beets"],
)
SCENARIOS = {
    "below": 0.8,
    "average": 1.0,
    "above": 1.2,
}  # yield multipliers, equally likely
LAND, BEET_QUOTA, BEET_PRICE_ABOVE_QUOTA = 500, 6000, 10


def plan(scenarios, fixed_acres=None):
    """Minimize the expected cost over the given scenarios; optionally for given acres."""
    m = gp.Container()
    c = gp.Set(m, "c", records=list(CROPS.index), description="crops")
    a = gp.Set(m, "a", records=list(CROPS.columns), description="attributes")
    s = gp.Set(m, "s", records=scenarios, description="scenarios")
    crop = gp.Parameter(m, "crop", domain=[c, a], records=CROPS, uels_on_axes=True)
    multiplier = gp.Parameter(m, "multiplier", domain=s, records=[(k, SCENARIOS[k]) for k in scenarios])

    acres = gp.Variable(m, "acres", type="positive", domain=c, description="first stage decision")
    if fixed_acres is not None:
        acres.fx[c] = gp.Parameter(m, "fixed_acres", domain=c, records=list(fixed_acres.items()))[c]
    buy = gp.Variable(m, "buy", type="positive", domain=[c, s])
    buy.fx["beets", s] = 0
    sell = gp.Variable(m, "sell", type="positive", domain=[c, s])
    sell.up["beets", s] = BEET_QUOTA
    excess = gp.Variable(
        m,
        "excess",
        type="positive",
        domain=[c, s],
        description="beets sold above the quota",
    )
    excess.fx[c, s].where[~c.sameAs("beets")] = 0

    land = gp.Equation(m, "land")
    land[...] = gp.Sum(c, acres[c]) <= LAND
    balance = gp.Equation(m, "balance", domain=[c, s])
    balance[c, s] = (
        multiplier[s] * crop[c, "yield"] * acres[c] + buy[c, s] - sell[c, s] - excess[c, s] >= crop[c, "required"]
    )

    trade = gp.Sum(
        c,
        crop[c, "buy"] * buy[c, s] - crop[c, "sell"] * sell[c, s] - BEET_PRICE_ABOVE_QUOTA * excess[c, s],
    )
    model = gp.Model(
        m,
        "farmer",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum(c, crop[c, "plant"] * acres[c]) + gp.Sum(s, trade) / len(scenarios),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return model.objective_value, acres.toDict()


def solve():
    scenarios = list(SCENARIOS)
    rp, acres = plan(scenarios)
    ws = sum(plan([s])[0] for s in scenarios) / len(scenarios)
    _, ev_acres = plan(["average"])
    eev, _ = plan(scenarios, fixed_acres=ev_acres)
    return {
        "objective": rp,
        "acres": acres,
        "ev_acres": ev_acres,
        "ws": ws,
        "eev": eev,
        "evpi": rp - ws,
        "vss": eev - rp,
    }


if __name__ == "__main__":
    print(solve())
