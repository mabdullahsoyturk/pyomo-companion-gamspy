"""Assignment of four workers to four jobs in minimum total hours (E04_the_assignment_problem.py)."""

import gamspy as gp
import pandas as pd

HOURS = pd.DataFrame(
    [[9, 2, 7, 8], [6, 4, 3, 7], [5, 8, 1, 8], [7, 6, 9, 4]],
    index=["Asha", "Bilal", "Chen", "Dina"],
    columns=["Weld", "Paint", "Assemble", "Inspect"],
)


def solve():
    m = gp.Container()
    w = gp.Set(m, "w", records=list(HOURS.index), description="workers")
    j = gp.Set(m, "j", records=list(HOURS.columns), description="jobs")
    hours = gp.Parameter(m, "hours", domain=[w, j], records=HOURS, uels_on_axes=True)

    x = gp.Variable(m, "x", type="binary", domain=[w, j], description="worker does job")
    one_job = gp.Equation(m, "one_job", domain=w)
    one_job[w] = gp.Sum(j, x[w, j]) == 1
    one_worker = gp.Equation(m, "one_worker", domain=j)
    one_worker[j] = gp.Sum(w, x[w, j]) == 1

    model = gp.Model(
        m,
        "assignment",
        equations=m.getEquations(),
        problem="MIP",
        sense="min",
        objective=gp.Sum([w, j], hours[w, j] * x[w, j]),
    )
    model.solve(options=gp.Options(relative_optimality_gap=0))
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {
        "objective": model.objective_value,
        "assignment": {worker: job for (worker, job), level in x.toDict().items() if level > 0.5},
    }


if __name__ == "__main__":
    print(solve())
