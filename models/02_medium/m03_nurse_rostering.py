"""Weekly roster of eight nurses with day-off requests as soft constraints (M03_nurse_rostering.py)."""

import gamspy as gp

NURSES = ["Ana", "Ben", "Cara", "Dev", "Eli", "Fay", "Gus", "Hana"]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
NEED = {"D": 2, "E": 2, "N": 1}
REQUESTS = [
    ("Ana", "Sat"),
    ("Ana", "Sun"),
    ("Ben", "Mon"),
    ("Cara", "Wed"),
    ("Dev", "Fri"),
    ("Eli", "Sat"),
    ("Fay", "Sun"),
    ("Gus", "Tue"),
    ("Hana", "Fri"),
]
REQUEST_PENALTY, NIGHT_PENALTY = 10, 1
MIN_SHIFTS, MAX_SHIFTS = 3, 5


def solve():
    m = gp.Container()
    n = gp.Set(m, "n", records=NURSES, description="nurses")
    d = gp.Set(m, "d", records=DAYS, description="days")
    s = gp.Set(m, "s", records=list(NEED), description="day, evening and night shift")
    request = gp.Set(m, "request", domain=[n, d], records=REQUESTS, description="requested days off")
    need = gp.Parameter(m, "need", domain=s, records=list(NEED.items()))

    x = gp.Variable(m, "x", type="binary", domain=[n, d, s])
    coverage = gp.Equation(m, "coverage", domain=[d, s])
    coverage[d, s] = gp.Sum(n, x[n, d, s]) == need[s]
    one_shift = gp.Equation(m, "one_shift", domain=[n, d])
    one_shift[n, d] = gp.Sum(s, x[n, d, s]) <= 1
    min_work = gp.Equation(m, "min_work", domain=n)
    min_work[n] = gp.Sum([d, s], x[n, d, s]) >= MIN_SHIFTS
    max_work = gp.Equation(m, "max_work", domain=n)
    max_work[n] = gp.Sum([d, s], x[n, d, s]) <= MAX_SHIFTS
    rest = gp.Equation(m, "rest", domain=[n, d], description="no day shift after a night shift")
    rest[n, d].where[~d.last] = x[n, d, "N"] + x[n, d.lead(1), "D"] <= 1

    model = gp.Model(
        m,
        "rostering",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=REQUEST_PENALTY * gp.Sum([request[n, d], s], x[n, d, s])
        + NIGHT_PENALTY * gp.Sum([n, d], x[n, d, "N"]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    roster = {nurse: dict.fromkeys(DAYS, "") for nurse in NURSES}
    for (nurse, day, shift), level in x.toDict().items():
        if level > 0.5:
            roster[nurse][day] = shift
    return {
        "objective": model.objective_value,
        "roster": roster,
        "requests_broken": [r for r in REQUESTS if roster[r[0]][r[1]]],
    }


if __name__ == "__main__":
    print(solve())
