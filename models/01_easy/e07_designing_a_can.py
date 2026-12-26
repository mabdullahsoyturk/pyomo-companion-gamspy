"""Cylinder of given volume with the least surface, a small NLP (E07_designing_a_can.py)."""

import math

import gamspy as gp

VOLUME = 500.0


def solve():
    m = gp.Container()
    r = gp.Variable(m, "r", description="radius in cm")
    r.lo, r.up, r.l = 0.5, 20, 3
    h = gp.Variable(m, "h", description="height in cm")
    h.lo, h.up, h.l = 0.5, 50, 10
    volume = gp.Equation(m, "volume")
    volume[...] = math.pi * gp.math.sqr(r) * h == VOLUME

    model = gp.Model(
        m,
        "can",
        equations=[volume],
        problem="NLP",
        sense="min",
        objective=2 * math.pi * gp.math.sqr(r) + 2 * math.pi * r * h,
    )
    model.solve(solver="CONOPT")
    assert model.status == gp.ModelStatus.OptimalLocal
    return {
        "objective": model.objective_value,
        "r": float(r.toValue()),
        "h": float(h.toValue()),
    }


if __name__ == "__main__":
    print(solve())
