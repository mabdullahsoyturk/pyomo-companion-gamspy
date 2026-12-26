"""Weighted completion time on one machine with release dates (M08_single_machine_scheduling_with_disjunctive_big.py).

Each pair of jobs is ordered by one binary variable and two big-M constraints.
"""

import gamspy as gp

DURATION = {"A": 4, "B": 2, "C": 6, "D": 3, "E": 5, "F": 1}
RELEASE = {"A": 0, "B": 1, "C": 2, "D": 0, "E": 6, "F": 8}
WEIGHT = {"A": 2, "B": 5, "C": 1, "D": 3, "E": 4, "F": 6}
BIG_M = max(RELEASE.values()) + sum(DURATION.values())


def solve():
    m = gp.Container()
    j = gp.Set(m, "j", records=list(DURATION), description="jobs")
    k = gp.Alias(m, "k", alias_with=j)
    pair = gp.Set(m, "pair", domain=[j, k])
    pair[j, k] = gp.Ord(j) < gp.Ord(k)
    duration = gp.Parameter(m, "duration", domain=j, records=list(DURATION.items()))
    release = gp.Parameter(m, "release", domain=j, records=list(RELEASE.items()))
    weight = gp.Parameter(m, "weight", domain=j, records=list(WEIGHT.items()))

    start = gp.Variable(m, "start", domain=j)
    start.lo[j] = release[j]
    start.up[j] = BIG_M
    before = gp.Variable(m, "before", type="binary", domain=[j, k], description="j precedes k")
    j_first = gp.Equation(m, "j_first", domain=[j, k])
    j_first[pair[j, k]] = start[j] + duration[j] <= start[k] + BIG_M * (1 - before[j, k])
    k_first = gp.Equation(m, "k_first", domain=[j, k])
    k_first[pair[j, k]] = start[k] + duration[k] <= start[j] + BIG_M * before[j, k]

    model = gp.Model(
        m,
        "single_machine",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum(j, weight[j] * (start[j] + duration[j])),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    starts = start.toDict()
    return {
        "objective": model.objective_value,
        "sequence": sorted(starts, key=starts.get),
        "start": starts,
    }


if __name__ == "__main__":
    print(solve())
