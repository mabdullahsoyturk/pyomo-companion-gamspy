"""Vaccination policy for an SIR epidemic, an optimal control problem (H07_optimal_epidemic_control_with_pyomo_dae.py).

Pyomo.DAE discretizes the equations automatically. Here the same scheme is written out: orthogonal
collocation at three Radau points on 80 finite elements, with a control that is constant on each element.
The NLP is nonconvex, so the solution is a local optimum.

The upstream script fixes the initial infected fraction at 0.01, but then overwrites it with 0.05 while
setting starting values, so its printed results belong to 0.05. Both cases are solved here.
"""

import gamspy as gp
import numpy as np

BETA, GAMMA, HORIZON, MAX_RATE = 0.3, 0.1, 160, 0.05
ELEMENTS = 80
RADAU = [(4 - 6**0.5) / 10, (4 + 6**0.5) / 10, 1.0]
STATES = ["S", "I", "R", "J"]
CASES = {"intended": 0.01, "as_run": 0.05}  # initial infected fraction


def collocation_matrix():
    """Derivatives of the Lagrange polynomials through 0 and the Radau points, at the Radau points."""
    nodes = np.array([0.0, *RADAU])
    columns = []
    for k, node in enumerate(nodes):
        others = np.delete(nodes, k)
        columns.append(np.polyval(np.polyder(np.poly(others) / np.prod(node - others)), RADAU))
    return np.array(columns).T


def simulate(control, infected_at_start):
    m = gp.Container()
    f = gp.Set(
        m,
        "f",
        records=[f"f{k}" for k in range(1, ELEMENTS + 1)],
        description="finite elements",
    )
    q = gp.Set(
        m,
        "q",
        records=["c0", "c1", "c2", "c3"],
        description="element start and collocation points",
    )
    c = gp.Set(m, "c", domain=q, records=["c1", "c2", "c3"], description="collocation points")
    y = gp.Set(
        m,
        "y",
        records=STATES,
        description="susceptible, infected, removed, accumulated cost",
    )
    matrix = collocation_matrix()
    a = gp.Parameter(
        m,
        "a",
        domain=[c, q],
        records=[(f"c{r + 1}", f"c{k}", matrix[r, k]) for r in range(3) for k in range(4)],
    )
    initial = gp.Parameter(m, "initial", domain=y, records=[("S", 0.99), ("I", infected_at_start)])
    width = HORIZON / ELEMENTS

    x = gp.Variable(m, "x", domain=[y, f, q], description="states")
    dx = gp.Variable(m, "dx", domain=[y, f, q], description="time derivatives")
    u = gp.Variable(m, "u", type="positive", domain=f, description="vaccination rate")
    u.up[f] = MAX_RATE if control else 0
    x.lo[y, f, c].where[~y.sameAs("J")] = 0
    x.up[y, f, c].where[~y.sameAs("J")] = 1
    time = (gp.Ord(f) / ELEMENTS) * HORIZON
    x.l["S", f, q] = 0.99 - 0.5 * time / HORIZON
    x.l["I", f, q] = 0.05
    x.l["R", f, q] = 0.5 * time / HORIZON
    x.l["J", f, q] = 0.05 * time

    begin = gp.Equation(m, "begin", domain=[y, f], description="states are continuous")
    begin[y, f] = x[y, f, "c0"] == initial[y].where[f.first] + x[y, f.lag(1), "c3"]
    collocation = gp.Equation(m, "collocation", domain=[y, f, q])
    collocation[y, f, c] = width * dx[y, f, c] == gp.Sum(q, a[c, q] * x[y, f, q])
    susceptible = gp.Equation(m, "susceptible", domain=[f, q])
    susceptible[f, c] = dx["S", f, c] == -BETA * x["S", f, c] * x["I", f, c] - u[f] * x["S", f, c]
    infected = gp.Equation(m, "infected", domain=[f, q])
    infected[f, c] = dx["I", f, c] == BETA * x["S", f, c] * x["I", f, c] - GAMMA * x["I", f, c]
    removed = gp.Equation(m, "removed", domain=[f, q])
    removed[f, c] = dx["R", f, c] == GAMMA * x["I", f, c] + u[f] * x["S", f, c]
    cost = gp.Equation(m, "cost", domain=[f, q])
    cost[f, c] = dx["J", f, c] == x["I", f, c] + 2 * gp.math.sqr(u[f])

    last = f"f{ELEMENTS}"
    model = gp.Model(
        m,
        "sir",
        equations=m.getEquations(),
        problem="NLP",
        sense="min",
        objective=x["J", last, "c3"] + 0,
    )
    model.solve(solver="IPOPT")
    assert model.status == gp.ModelStatus.OptimalLocal
    states = x.toDict()
    return {
        "objective": model.objective_value,
        "peak": max(level for key, level in states.items() if key[0] == "I"),
        "final_susceptible": states["S", last, "c3"],
    }


def solve():
    return {
        case: {
            "no_control": simulate(False, start),
            "optimal_control": simulate(True, start),
        }
        for case, start in CASES.items()
    }


if __name__ == "__main__":
    print(solve())
