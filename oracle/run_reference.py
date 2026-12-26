"""Run the original Pyomo examples; record their results in oracle/expected.json and their random data in data/.

    python oracle/run_reference.py <checkout of The_Pyomo_Companion> [E01 M03 ...]

The scripts are executed unmodified. Only `SolverFactory("highs")` is wrapped to
set a zero MIP gap, and matplotlib uses a file backend. ipopt, bonmin and couenne
must be on the PATH. With example ids, only these entries are updated.

Values that the scripts compute but do not keep are obtained by calling the
functions of the script again (R05 bootstrap samples, R07 in-sample profits).
"""

import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pyomo.environ as pyo

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = Path(sys.argv[1]).resolve()
ONLY = sys.argv[2:]
original_factory = pyo.SolverFactory


def exact_factory(name, *args, **kwargs):
    solver = original_factory(name, *args, **kwargs)
    if name == "highs":
        solver.options["mip_rel_gap"] = 0.0
    return solver


val = pyo.value


def values(var):
    return {str(k): val(var[k]) for k in var}


def plain(obj):
    if isinstance(obj, dict):
        return {str(k): plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray, pd.Series)):
        return [plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save(name, **data):
    (ROOT / "data" / f"{name}.json").write_text(json.dumps(plain(data)) + "\n")


def e01(ns):
    m = ns["model"]
    return {"objective": val(m.profit), "make": {"table": val(m.x), "chair": val(m.y)}}


def e10(ns):
    # The model was last solved with 41 oven hours: solve the original one again for its duals.
    m = ns["m"]
    out = {"objective_41_oven_hours": val(m.profit)}
    m.avail["oven"] = ns["avail"]["oven"]
    ns["solver"].solve(m)
    return {
        "objective": val(m.profit),
        "make": values(m.make),
        "reduced_cost": {p: m.rc[m.make[p]] for p in m.P},
        "shadow_price": {r: m.dual[m.res[r]] for r in m.R},
        **out,
    }


def m01(ns):
    save(
        "m01",
        distance=ns["dist"],
        demand=ns["demand"],
        fixed=ns["fixed"],
        capacity=ns["cap"],
    )
    return {"objective": val(ns["m"].cost), "open": [str(j) for j in ns["opened"]]}


def m02(ns):
    # After the frontier loop the model holds the last target: solve the 8% case again.
    m, solver = ns["m"], ns["solver"]
    m.R = 0.08
    for i in m.A:
        m.w[i].set_value(1 / ns["n"])
    solver.solve(m)
    return {
        "objective": val(m.risk),
        "weights": {ns["assets"][i]: val(m.w[i]) for i in m.A},
        "frontier_volatility": [v for v, _ in ns["frontier"]],
    }


def m06(ns):
    save("m06", x=ns["x"], y=ns["y"])
    return {
        kind: {
            "objective": val(ns[kind].obj),
            "intercept": val(ns[kind].a),
            "slope": val(ns[kind].b),
        }
        for kind in ("l2", "l1")
    }


def h01(ns):
    save("h01", xy=ns["xy"])
    return {"objective": val(ns["m"].length)}


def h02(ns):
    save("h02", xy=ns["xy"], demand=ns["demand"])
    return {"objective": val(ns["m"].dist)}


def h03(ns):
    return {"objective": val(ns["m"].cost)}


def h04(ns):
    return {
        "objective": ns["RP"],
        "capacity": ns["K_sp"],
        "ev_capacity": ns["K_ev"],
        "eev": ns["EEV"],
        "ws": ns["WS"],
        "vss": ns["RP"] - ns["EEV"],
        "evpi": ns["WS"] - ns["RP"],
    }


def h07(ns):
    # The script fixes I(0) = 0.01, but its loop over initial guesses then overwrites the fixed value with 0.05.
    # Record the run as published and a run in which I(0) is fixed to 0.01 again.
    out = {}
    for case, initial in (("as_run", None), ("intended", 0.01)):
        for key, control in (("no_control", False), ("optimal_control", True)):
            m = ns["build"](control)
            if initial is not None:
                m.I[0].fix(initial)
            pyo.SolverFactory("ipopt").solve(m)
            out.setdefault(case, {})[key] = {
                "objective": val(m.obj),
                "peak": max(val(m.I[t]) for t in m.t),
            }
            if not control:  # with control the objective is flat in this value
                out[case][key]["final_susceptible"] = val(m.S[160])
    assert out["as_run"]["optimal_control"]["peak"] == max(ns["results"]["optimal control"][1])
    return out


def h08(ns):
    m, out = ns["m"], {}
    for gamma in range(5):
        m.Gamma = gamma
        ns["solver"].solve(m)
        x = np.array([val(m.x[j]) for j in ns["J"]])
        violated = np.mean((ns["scen"] @ x > np.array(ns["b"]) + 1e-9).any(axis=1))
        out[str(gamma)] = {
            "objective": val(m.profit),
            "plan": list(x),
            "violation_rate": violated,
        }
    return out


def h09(ns):
    # Reproduce the 20 random starting points of the script.
    rng = ns["random"]
    rng.seed(1)
    names = [v.name for v in ns["haverly"]().component_data_objects(pyo.Var)]
    bounds = {v.name: v.bounds for v in ns["haverly"]().component_data_objects(pyo.Var)}
    save("h09", starts=[{n: rng.uniform(*bounds[n]) for n in names} for _ in range(20)])
    return {"objective": val(ns["g"].profit), "local_optima": sorted(ns["found"])}


def h10(ns):
    save("h10", demand=ns["d"], capacity=ns["cap"], fixed=ns["f"], transport=ns["c"])
    return {
        "objective": ns["UB"],
        "full_milp": val(ns["full"].obj),
        "open": [str(j) for j in ns["J"] if val(ns["full"].y[j]) > 0.5],
    }


def r01(ns):
    save("r01", weights=ns["W"], biases=ns["b"])
    return {
        "objective": val(ns["m"].yhat),
        "x": list(ns["xs"]),
        "free_binaries": ns["n_bin"],
    }


def r02(ns):
    save(
        "r02",
        survey=ns["G"],
        beta0=ns["beta0"],
        beta=ns["beta"],
        cost=ns["cost"],
        nutrients=ns["nutr"],
    )
    out = {}
    for key, kwargs in (
        ("cost_only", {}),
        ("learned", {"learned": True}),
        ("learned_trust", {"learned": True, "trust": True}),
    ):
        grams, cost = ns["plan"](**kwargs)
        out[key] = {
            "objective": cost,
            "grams": dict(zip(ns["foods"], grams)),
            "acceptance_model": ns["clf"].predict_proba(grams[None] / 100)[0, 1],
            "acceptance_true": 1 / (1 + np.exp(-ns["true_logit"](grams))),
        }
    return out


def r03(ns):
    names = ("Xtr", "Ctr", "Xte", "Cte")
    np.savez_compressed(
        ROOT / "data" / "r03.npz",
        **{k: ns[k] for k in names},
        ls_coef=ns["ls"].coef_,
        ls_intercept=ns["ls"].intercept_,
        spo_coef=ns["B_avg"],
        spo_intercept=ns["b_avg"],
    )
    ls, regret = ns["ls"], ns["regret"]
    return {
        "regret_two_stage": regret(lambda x: ls.predict(x[None])[0], ns["Xte"], ns["Cte"]),
        "regret_spo": regret(lambda x: ns["B_avg"] @ x + ns["b_avg"], ns["Xte"], ns["Cte"]),
    }


def r04(ns):
    return {
        "objective": ns["RP"],
        "acres": ns["acres"],
        "ev_acres": ns["ev_plan"],
        "ws": ns["WS"],
        "eev": ns["EEV"],
        "evpi": ns["RP"] - ns["WS"],
        "vss": ns["EEV"] - ns["RP"],
    }


def r05(ns):
    boot = ns["pest"].theta_est_bootstrap(200, seed=7, return_samples=True)
    np.testing.assert_allclose(boot[["asymptote", "rate"]], ns["boot"][["asymptote", "rate"]])
    save("r05", hour=ns["data"]["hour"], y=ns["data"]["y"], samples=list(boot["samples"]))
    # Some resamples do not determine the parameters (the script counts them as degenerate): the rate can then
    # grow without changing the fit, so only the other resamples have a reproducible estimate.
    regular = boot[(boot["rate"] <= 3) & (boot["asymptote"] >= 0)]
    return {
        "objective": ns["obj"],
        "theta": dict(ns["theta"]),
        "ci_asymptote": list(ns["ci"]["asymptote"]),
        "degenerate": len(boot) - len(regular),
        "bootstrap": {k: [row["asymptote"], row["rate"]] for k, row in regular.iterrows()},
    }


def r06(ns):
    m, out = ns["m"], {}
    for key, name in (("big_m", "gdp.bigm"), ("hull", "gdp.hull")):
        mi = m.clone()
        pyo.TransformationFactory(name).apply_to(mi)
        relax = mi.clone()
        pyo.TransformationFactory("core.relax_integer_vars").apply_to(relax)
        ns["solver"].solve(relax)
        ns["solver"].solve(mi)
        out[key] = {"objective": val(mi.L), "lp_bound": val(relax.obj)}
    return out


def r07(ns):
    save("r07", price=ns["price"], tests=ns["tests"], scenarios=ns["methods"])
    out = {"perfect": ns["perfect"], "expected": {}, "actual": {}}
    for (name, scenarios), row in zip(ns["methods"].items(), ns["rows"]):
        bids, expected = ns["wp"](list(scenarios))
        out["expected"][name] = expected
        out["actual"][name] = np.mean([ns["wp"]([w], bids=bids)[1] for w in ns["tests"]])
        assert round(out["actual"][name]) == row[2]
    del out["actual"]["conditional (3)"]  # these bids are not unique
    return out


def r08(ns):
    save("r08", price=ns["price"])
    out = {}
    for cost in (0, 50, 100, 150, 200, 300):
        c = cost * 1000 / (5000 * 0.8)
        revenue, throughput = ns["run"](c)
        out[str(cost)] = {
            "objective": revenue - c * throughput,
            "throughput": throughput,
            "blind_true_net": ns["rev0"] - c * ns["thr0"],
        }
    return out


def r09(ns):
    return {
        key: {"objective": val(ns["out"][label].obj)}
        for key, label in (("smart_charging", "smart charging"), ("v2g", "V2G"))
    }


def r10(ns):
    return {
        "objective": val(ns["model"].obj),
        "attempts": ns["attempt"],
        "plan": values(ns["model"].x),
    }


def objective(name, *variables):
    """Extractor for scripts with one model `m`: the objective and the listed (unique) solution values."""

    def extract(ns):
        m = ns["m"]
        out = {"objective": val(getattr(m, name))}
        for v in variables:
            var = getattr(m, v)
            out[v] = values(var) if var.is_indexed() else val(var)
        return out

    return extract


def m10(ns):
    m = ns["m"]
    return {"objective": val(m.cost), "open": [d for d in m.D if val(m.open[d]) > 0.5]}


EXTRACT = {
    "E01": e01,
    "E02": objective("total_cost", "servings"),
    "E03": objective("cost"),
    "E04": objective("total"),
    "E05": objective("value"),
    "E06": objective("cost", "kg"),
    "E07": objective("area", "r", "h"),
    "E08": objective("headcount"),
    "E09": objective("total"),
    "E10": e10,
    "M01": m01,
    "M02": m02,
    "M03": objective("penalty"),
    "M04": objective("cost"),
    "M05": objective("total"),
    "M06": m06,
    "M07": objective("trucks"),
    "M08": objective("obj"),
    "M09": objective("total"),
    "M10": m10,
    "H01": h01,
    "H02": h02,
    "H03": h03,
    "H04": h04,
    "H05": objective("obj"),
    "H06": objective("obj"),
    "H07": h07,
    "H08": h08,
    "H09": h09,
    "H10": h10,
    "R01": r01,
    "R02": r02,
    "R03": r03,
    "R04": r04,
    "R05": r05,
    "R06": r06,
    "R07": r07,
    "R08": r08,
    "R09": r09,
    "R10": r10,
}

# Remarks and tolerances that belong to an entry, see the header of tests/test_models.py.
EXTRA = json.loads((ROOT / "oracle" / "notes.json").read_text())


def main():
    pyo.SolverFactory = exact_factory
    path = ROOT / "oracle" / "expected.json"
    cases = json.loads(path.read_text()) if path.exists() else {}
    os.chdir(tempfile.mkdtemp())  # the scripts save figures
    for script in sorted((UPSTREAM / "examples").glob("0*/*.py")):
        key = script.stem[:3]
        if ONLY and key not in ONLY:
            continue
        namespace = runpy.run_path(str(script))
        source = script.relative_to(UPSTREAM)
        cases[f"models/{source.parent.name}/{script.stem.lower()}.py"] = {
            "source": source.as_posix(),
            "kind": "executed",
            **EXTRA.get(key, {}),
            "expected": plain(EXTRACT[key](namespace)),
        }
        path.write_text(json.dumps(dict(sorted(cases.items())), indent=1) + "\n")


main()
