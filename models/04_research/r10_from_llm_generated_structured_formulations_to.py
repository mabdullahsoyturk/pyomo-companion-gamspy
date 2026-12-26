"""Build and solve a model from a structured specification (R10_from_llm_generated_structured_formulations_to.py).

Upstream mimics a language model that first returns a faulty and then a corrected specification; both are
constants in the script. The specification format is kept, but its expressions use GAMSPy syntax. They are
evaluated without builtins; still, only expressions from a trusted source should be used.
"""

import gamspy as gp

FAULTY = {
    "type": "LP",
    "sets": [
        {"name": "P", "elements": ["bread", "cake", "pie"]},
        {"name": "R", "elements": ["oven", "labor"]},
    ],
    "parameters": [
        {
            "name": "profit",
            "index_set": "P",
            "values": {"bread": 3, "cake": 8, "pie": 6},
        },
        {
            "name": "use",
            "index_set": ["R", "P"],
            "values": [
                ["oven", "bread", 1],
                ["oven", "cake", 2],
                ["oven", "pie", 1.5],
                ["labor", "bread", 2],
                ["labor", "cake", 3],
                ["labor", "pie", 2.5],
            ],
        },
        {"name": "avail", "index_set": "R", "values": {"oven": 80, "labor": 130}},
    ],
    "variables": [{"name": "x", "index_set": "P", "domain": "positive", "description": "batches"}],
    "objective": {"sense": "max", "expression": "Sum(P, profit[P] * x[P])"},
    "constraints": [
        {
            "name": "capacity",
            "forall": "R",
            "expression": "Sum(P, use[R, P] * x[P]) <= cap[R]",
        },  # no symbol `cap`
        {"name": "min_bread", "expression": "x['bread'] >= 10"},
    ],
}
CORRECTED = {
    **FAULTY,
    "constraints": [
        {
            "name": "capacity",
            "forall": "R",
            "expression": "Sum(P, use[R, P] * x[P]) <= avail[R]",
        },
        {"name": "min_bread", "expression": "x['bread'] >= 10"},
    ],
}


def build(spec):
    m = gp.Container()
    symbols = {
        "__builtins__": {},
        "Sum": gp.Sum,
        "exp": gp.math.exp,
        "log": gp.math.log,
        "sqrt": gp.math.sqrt,
    }

    def domain(item):
        names = item.get("index_set") or []
        return [symbols[name] for name in ([names] if isinstance(names, str) else names)]

    for item in spec["sets"]:
        symbols[item["name"]] = gp.Set(m, item["name"], records=item["elements"])
    for item in spec["parameters"]:
        values = item["values"]
        records = list(values.items()) if isinstance(values, dict) else values
        symbols[item["name"]] = gp.Parameter(m, item["name"], domain=domain(item), records=records)
    for item in spec["variables"]:
        symbols[item["name"]] = gp.Variable(m, item["name"], type=item["domain"], domain=domain(item))
    for item in spec["constraints"]:
        index = symbols[item["forall"]] if "forall" in item else ...
        equation = gp.Equation(m, item["name"], domain=[] if index is ... else [index])
        equation[index] = eval(item["expression"], symbols)
    objective = eval(spec["objective"]["expression"], symbols)
    return gp.Model(
        m,
        "generated",
        equations=m.getEquations(),
        problem=spec["type"],
        sense=spec["objective"]["sense"],
        objective=objective,
    )


def violations(model, tolerance=1e-6):
    """Names of the constraints that the solution violates, from levels and bounds."""
    bad = []
    for equation in model.equations:
        records = equation.records
        outside = (records["level"] < records["lower"] - tolerance) | (records["level"] > records["upper"] + tolerance)
        if outside.any():
            bad.append(equation.name)
    return bad


def solve():
    errors = []
    for attempt, spec in enumerate([FAULTY, CORRECTED], start=1):
        try:
            model = build(spec)
        except NameError as error:  # upstream feeds the message back to the language model
            errors.append(str(error))
            continue
        model.solve()
        assert model.status == gp.ModelStatus.OptimalGlobal
        plan = model.container["x"].toDict()
        return {
            "objective": model.objective_value,
            "attempts": attempt,
            "plan": plan,
            "errors": errors,
            "violations": violations(model),
        }
    raise RuntimeError("no valid specification")


if __name__ == "__main__":
    print(solve())
