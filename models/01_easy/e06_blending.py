"""Animal feed blend with protein and fibre limits on a fixed batch size (E06_blending.py)."""

import gamspy as gp
import pandas as pd

DATA = pd.DataFrame(
    {
        "cost": [0.30, 0.90, 0.25],
        "protein": [0.09, 0.44, 0.15],
        "fibre": [0.02, 0.07, 0.11],
        "available": [800, 500, 400],
    },
    index=["Corn", "SoybeanMeal", "WheatBran"],
)
TOTAL, MIN_PROTEIN, MAX_FIBRE = 1000, 0.20, 0.06


def solve():
    m = gp.Container()
    i = gp.Set(m, "i", records=list(DATA.index), description="ingredients")
    a = gp.Set(m, "a", records=list(DATA.columns), description="attributes")
    data = gp.Parameter(m, "data", domain=[i, a], records=DATA, uels_on_axes=True)

    kg = gp.Variable(m, "kg", type="positive", domain=i)
    kg.up[i] = data[i, "available"]
    batch = gp.Equation(m, "batch")
    batch[...] = gp.Sum(i, kg[i]) == TOTAL
    protein = gp.Equation(m, "protein")
    protein[...] = gp.Sum(i, data[i, "protein"] * kg[i]) >= MIN_PROTEIN * TOTAL
    fibre = gp.Equation(m, "fibre")
    fibre[...] = gp.Sum(i, data[i, "fibre"] * kg[i]) <= MAX_FIBRE * TOTAL

    model = gp.Model(
        m,
        "blending",
        equations=m.getEquations(),
        problem="LP",
        sense="min",
        objective=gp.Sum(i, data[i, "cost"] * kg[i]),
    )
    model.solve()
    assert model.status == gp.ModelStatus.OptimalGlobal
    return {"objective": model.objective_value, "kg": kg.toDict()}


if __name__ == "__main__":
    print(solve())
