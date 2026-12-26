"""Strip packing of six rectangles, big-M and hull form of the disjunctions (R06_logic_based_modeling.py).

Upstream states a four-way disjunction per pair of rectangles and transforms it with Pyomo.GDP.
Both transformations are written out here, with the same constants, so the LP bounds match too.
"""

import itertools

import gamspy as gp

WIDTHS, HEIGHTS, STRIP = [6, 4, 3, 5, 2, 7], [3, 5, 4, 2, 6, 3], 10
MAX_LENGTH = sum(HEIGHTS)


def build(formulation, relaxed):
    m = gp.Container()
    r = gp.Set(m, "r", records=range(len(WIDTHS)), description="rectangles")
    i, j = gp.Alias(m, "i", alias_with=r), gp.Alias(m, "j", alias_with=r)
    a = gp.Set(m, "a", records=["x", "y"], description="axes")
    e = gp.Set(
        m,
        "e",
        records=["first", "second"],
        description="rectangle of the pair that comes first on the axis",
    )
    pair = gp.Set(
        m,
        "pair",
        domain=[r, r],
        records=list(itertools.combinations(range(len(WIDTHS)), 2)),
    )
    size = gp.Parameter(
        m,
        "size",
        domain=[r, a],
        records=[(k, "x", w) for k, w in enumerate(WIDTHS)] + [(k, "y", h) for k, h in enumerate(HEIGHTS)],
    )
    room = gp.Parameter(m, "room", domain=a, records=[("x", STRIP), ("y", MAX_LENGTH)])

    position = gp.Variable(m, "position", type="positive", domain=[r, a], description="lower left corner")
    position.up[r, a] = room[a] - size[r, a]
    length = gp.Variable(m, "length", description="used length of the strip")
    length.lo, length.up = max(HEIGHTS), MAX_LENGTH
    chosen = gp.Variable(m, "chosen", type="binary", domain=[r, r, a, e], description="disjunct holds")

    top = gp.Equation(m, "top", domain=r)
    top[r] = position[r, "y"] + size[r, "y"] <= length
    one = gp.Equation(m, "one", domain=[r, r])
    one[pair] = gp.Sum([a, e], chosen[pair, a, e]) == 1

    if formulation == "big_m":
        before = gp.Equation(m, "before", domain=[r, r, a])
        before[pair[i, j], a] = position[i, a] + size[i, a] <= position[j, a] + room[a] * (1 - chosen[i, j, a, "first"])
        after = gp.Equation(m, "after", domain=[r, r, a])
        after[pair[i, j], a] = position[j, a] + size[j, a] <= position[i, a] + room[a] * (1 - chosen[i, j, a, "second"])
    else:
        # copies of both positions for every disjunct in which they appear, and one for all the other disjuncts
        copy_i = gp.Variable(m, "copy_i", type="positive", domain=[r, r, a, e])
        copy_j = gp.Variable(m, "copy_j", type="positive", domain=[r, r, a, e])
        rest_i = gp.Variable(m, "rest_i", type="positive", domain=[r, r, a])
        rest_j = gp.Variable(m, "rest_j", type="positive", domain=[r, r, a])
        before = gp.Equation(m, "before", domain=[r, r, a])
        before[pair[i, j], a] = (
            copy_i[i, j, a, "first"] + size[i, a] * chosen[i, j, a, "first"] <= copy_j[i, j, a, "first"]
        )
        after = gp.Equation(m, "after", domain=[r, r, a])
        after[pair[i, j], a] = (
            copy_j[i, j, a, "second"] + size[j, a] * chosen[i, j, a, "second"] <= copy_i[i, j, a, "second"]
        )
        for name, copy, rest, k in (("i", copy_i, rest_i, i), ("j", copy_j, rest_j, j)):
            split = gp.Equation(m, f"split_{name}", domain=[r, r, a])
            split[pair[i, j], a] = position[k, a] == gp.Sum(e, copy[i, j, a, e]) + rest[i, j, a]
            bound = gp.Equation(m, f"bound_{name}", domain=[r, r, a, e])
            bound[pair[i, j], a, e] = copy[i, j, a, e] <= (room[a] - size[k, a]) * chosen[i, j, a, e]
            bound_rest = gp.Equation(m, f"bound_rest_{name}", domain=[r, r, a])
            bound_rest[pair[i, j], a] = rest[i, j, a] <= (room[a] - size[k, a]) * (1 - gp.Sum(e, chosen[i, j, a, e]))

    return gp.Model(
        m,
        "packing",
        equations=m.getEquations(),
        problem="RMIP" if relaxed else "MIP",
        sense="min",
        objective=length + 0,
    )


def solve():
    result = {}
    for formulation in ("big_m", "hull"):
        relaxation = build(formulation, relaxed=True)
        relaxation.solve()
        model = build(formulation, relaxed=False)
        model.solve(options=gp.Options(relative_optimality_gap=0))
        assert relaxation.status == model.status == gp.ModelStatus.OptimalGlobal
        result[formulation] = {
            "objective": model.objective_value,
            "lp_bound": relaxation.objective_value,
        }
    result["area_bound"] = sum(w * h for w, h in zip(WIDTHS, HEIGHTS)) / STRIP
    return result


if __name__ == "__main__":
    print(solve())
