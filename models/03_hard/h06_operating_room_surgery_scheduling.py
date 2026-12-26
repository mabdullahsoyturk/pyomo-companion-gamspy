"""Assignment of surgeries to rooms and days, or deferral (H06_operating_room_surgery_scheduling.py)."""

import gamspy as gp

SURGERIES = [  # id, surgeon, hours, priority
    ("S01", "Rao", 3.5, "urgent"),
    ("S02", "Rao", 2.0, "normal"),
    ("S03", "Kim", 4.0, "urgent"),
    ("S04", "Kim", 1.5, "low"),
    ("S05", "Kim", 3.0, "normal"),
    ("S06", "Lee", 5.0, "urgent"),
    ("S07", "Lee", 2.5, "low"),
    ("S08", "Diaz", 3.0, "normal"),
    ("S09", "Diaz", 2.0, "low"),
    ("S10", "Rao", 4.5, "normal"),
    ("S11", "Lee", 3.5, "normal"),
    ("S12", "Diaz", 6.0, "low"),
]
DEFERRAL_PENALTY = {"normal": 1500, "low": 500}
SHIFT_HOURS, MAX_OVERTIME, OVERTIME_COST, DAY_COST = 6, 2, 1000, 10


def solve():
    m = gp.Container()
    d = gp.Set(m, "d", records=[1, 2, 3], description="days")
    s = gp.Set(m, "s", records=[row[0] for row in SURGERIES], description="surgeries")
    r = gp.Set(m, "r", records=["OR1", "OR2"], description="rooms")
    k = gp.Set(m, "k", records=["Rao", "Kim", "Lee", "Diaz"], description="surgeons")
    by = gp.Set(m, "by", domain=[s, k], records=[row[:2] for row in SURGERIES])
    urgent = gp.Set(
        m,
        "urgent",
        domain=s,
        records=[row[0] for row in SURGERIES if row[3] == "urgent"],
    )
    hours = gp.Parameter(m, "hours", domain=s, records=[(row[0], row[2]) for row in SURGERIES])
    penalty = gp.Parameter(
        m,
        "penalty",
        domain=s,
        records=[(row[0], DEFERRAL_PENALTY.get(row[3], 0)) for row in SURGERIES],
    )

    x = gp.Variable(m, "x", type="binary", domain=[s, r, d])
    defer = gp.Variable(m, "defer", type="binary", domain=s)
    overtime = gp.Variable(m, "overtime", type="positive", domain=[r, d])
    overtime.up[r, d] = MAX_OVERTIME
    works = gp.Variable(
        m,
        "works",
        type="binary",
        domain=[k, r, d],
        description="surgeon uses the room on the day",
    )
    defer.fx[urgent] = 0
    x.fx[urgent, r, "3"] = 0

    once = gp.Equation(m, "once", domain=s)
    once[s] = gp.Sum([r, d], x[s, r, d]) + defer[s] == 1
    time = gp.Equation(m, "time", domain=[r, d])
    time[r, d] = gp.Sum(s, hours[s] * x[s, r, d]) <= SHIFT_HOURS + overtime[r, d]
    link = gp.Equation(m, "link", domain=[s, k, r, d])
    link[by[s, k], r, d] = x[s, r, d] <= works[k, r, d]
    one_room = gp.Equation(m, "one_room", domain=[k, d])
    one_room[k, d] = gp.Sum(r, works[k, r, d]) <= 1

    model = gp.Model(
        m,
        "surgery",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=OVERTIME_COST * gp.Sum([r, d], overtime[r, d])
        + gp.Sum(s, penalty[s] * defer[s])
        + DAY_COST * gp.Sum([s, r, d], gp.Ord(d) * x[s, r, d]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "schedule": {surgery: (room, day) for (surgery, room, day), level in x.toDict().items() if level > 0.5},
        "deferred": [surgery for surgery, level in defer.toDict().items() if level > 0.5],
    }


if __name__ == "__main__":
    print(solve())
