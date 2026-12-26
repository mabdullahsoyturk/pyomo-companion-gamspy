# The Pyomo Companion examples in GAMSPy

GAMSPy translations of the 40 example programs that accompany *The Pyomo
Companion* by Mahir Absar Khan: small LPs, MIPs and NLPs, stochastic and robust
optimization, an optimal control problem, Benders decomposition, and models
that embed trained machine learning models.

Translated from the `examples` folder of
[Mahir-606/The_Pyomo_Companion_By_Mahir_Absar_Khan](https://github.com/Mahir-606/The_Pyomo_Companion_By_Mahir_Absar_Khan)
at commit `a6a63b32145c7ea9d7e65ab94f4fd8f19b94978a`.
This is an independent adaptation, not affiliated with the author.

Only the example code of that repository is MIT licensed. The book text is all
rights reserved, and nothing from it is included here; please read the book for
the problem descriptions and explanations.

## Usage

```sh
uv sync
uv run gamspy install solver ipopt scip --use-uv
uv run python models/02_medium/m05_minimum_cost_network_flow.py   # run one model
uv run pytest -n auto                                             # compare every model with its reference value
```

CPLEX and CONOPT come with GAMSPy; the second command adds IPOPT and SCIP.
`h07`, `r03` and `r07` are larger than the demo limits and need a
full or academic GAMSPy license.

## How the translations are checked

Each model defines `solve()`, which returns its results. The test suite compares
them with `oracle/expected.json`, which was recorded by running the original
Pyomo scripts with a zero MIP gap (HiGHS, Ipopt, Bonmin and Couenne):

```sh
uv run --group oracle python oracle/run_reference.py <checkout of the upstream repository>
```

Where a model has several optimal solutions, only the objective is compared.
Random data, trained weights and bootstrap samples were taken from the same runs
and stored in `data/`, so both sides use identical numbers. Remarks on single
models are in the `note` fields of `oracle/expected.json`.

Known upstream issue: in `H07` the loop that sets starting values overwrites the
fixed initial infected fraction 0.01 with 0.05, so the printed results belong to
0.05. The translation solves both cases, and both are checked.

## Models

| Model | Description | Translated from | Reference value |
|---|---|---|---|
| [01_easy/e01_the_furniture_workshop](models/01_easy/e01_the_furniture_workshop.py) | Two-product furniture LP with carpentry and painting hours (E01_the_furniture_workshop.py). | `examples/01_easy/E01_the_furniture_workshop.py` | executed |
| [01_easy/e02_the_diet_problem](models/01_easy/e02_the_diet_problem.py) | Cheapest diet meeting nutrient minimums with a cap on servings (E02_the_diet_problem.py). | `examples/01_easy/E02_the_diet_problem.py` | executed |
| [01_easy/e03_the_transportation_problem](models/01_easy/e03_the_transportation_problem.py) | Transportation from three warehouses to four stores (E03_the_transportation_problem.py). | `examples/01_easy/E03_the_transportation_problem.py` | executed |
| [01_easy/e04_the_assignment_problem](models/01_easy/e04_the_assignment_problem.py) | Assignment of four workers to four jobs in minimum total hours (E04_the_assignment_problem.py). | `examples/01_easy/E04_the_assignment_problem.py` | executed |
| [01_easy/e05_the_0_1_knapsack](models/01_easy/e05_the_0_1_knapsack.py) | Equipment selection under a budget, a 0-1 knapsack (E05_the_0_1_knapsack.py). | `examples/01_easy/E05_the_0_1_knapsack.py` | executed |
| [01_easy/e06_blending](models/01_easy/e06_blending.py) | Animal feed blend with protein and fibre limits on a fixed batch size (E06_blending.py). | `examples/01_easy/E06_blending.py` | executed |
| [01_easy/e07_designing_a_can](models/01_easy/e07_designing_a_can.py) | Cylinder of given volume with the least surface, a small NLP (E07_designing_a_can.py). | `examples/01_easy/E07_designing_a_can.py` | executed |
| [01_easy/e08_staff_shift_scheduling](models/01_easy/e08_staff_shift_scheduling.py) | Shift starts covering six periods of a day, each shift spanning two periods (E08_staff_shift_scheduling.py). | `examples/01_easy/E08_staff_shift_scheduling.py` | executed |
| [01_easy/e09_production_and_inventory_over_time](models/01_easy/e09_production_and_inventory_over_time.py) | Production and inventory plan over four months (E09_production_and_inventory_over_time.py). | `examples/01_easy/E09_production_and_inventory_over_time.py` | executed |
| [01_easy/e10_shadow_prices](models/01_easy/e10_shadow_prices.py) | Bakery LP with shadow prices, reduced costs and a re-solve with one more oven hour (E10_shadow_prices.py). | `examples/01_easy/E10_shadow_prices.py` | executed |
| [02_medium/m01_capacitated_facility_location](models/02_medium/m01_capacitated_facility_location.py) | Capacitated facility location with fixed costs (M01_capacitated_facility_location.py). | `examples/02_medium/M01_capacitated_facility_location.py` | executed |
| [02_medium/m02_markowitz_portfolio_and_the_efficient_frontier](models/02_medium/m02_markowitz_portfolio_and_the_efficient_frontier.py) | Minimum variance portfolio and efficient frontier (M02_markowitz_portfolio_and_the_efficient_frontier.py). | `examples/02_medium/M02_markowitz_portfolio_and_the_efficient_frontier.py` | executed |
| [02_medium/m03_nurse_rostering](models/02_medium/m03_nurse_rostering.py) | Weekly roster of eight nurses with day-off requests as soft constraints (M03_nurse_rostering.py). | `examples/02_medium/M03_nurse_rostering.py` | executed |
| [02_medium/m04_lot_sizing_with_setup_costs](models/02_medium/m04_lot_sizing_with_setup_costs.py) | Single item lot sizing with setup costs and tight big-M values (M04_lot_sizing_with_setup_costs.py). | `examples/02_medium/M04_lot_sizing_with_setup_costs.py` | executed |
| [02_medium/m05_minimum_cost_network_flow](models/02_medium/m05_minimum_cost_network_flow.py) | Minimum cost flow over a sparse set of capacitated arcs (M05_minimum_cost_network_flow.py). | `examples/02_medium/M05_minimum_cost_network_flow.py` | executed |
| [02_medium/m06_regression_as_optimization](models/02_medium/m06_regression_as_optimization.py) | Line fitting by least squares (QP) and by least absolute deviations (LP) (M06_regression_as_optimization.py). | `examples/02_medium/M06_regression_as_optimization.py` | executed |
| [02_medium/m07_bin_packing](models/02_medium/m07_bin_packing.py) | Bin packing of 14 parcels into trucks, with ordered bins against symmetry (M07_bin_packing.py). | `examples/02_medium/M07_bin_packing.py` | executed |
| [02_medium/m08_single_machine_scheduling_with_disjunctive_big](models/02_medium/m08_single_machine_scheduling_with_disjunctive_big.py) | Weighted completion time on one machine with release dates (M08_single_machine_scheduling_with_disjunctive_big.py). | `examples/02_medium/M08_single_machine_scheduling_with_disjunctive_big.py` | executed |
| [02_medium/m09_piecewise_linear_costs](models/02_medium/m09_piecewise_linear_costs.py) | Purchasing from two suppliers with concave piecewise linear costs (M09_piecewise_linear_costs.py). | `examples/02_medium/M09_piecewise_linear_costs.py` | executed |
| [02_medium/m10_two_echelon_supply_chain_from_pandas](models/02_medium/m10_two_echelon_supply_chain_from_pandas.py) | Two-echelon supply chain with data from data frames (M10_two_echelon_supply_chain_from_pandas.py). | `examples/02_medium/M10_two_echelon_supply_chain_from_pandas.py` | executed |
| [03_hard/h01_the_traveling_salesperson_problem_with_mtz](models/03_hard/h01_the_traveling_salesperson_problem_with_mtz.py) | Ten-city travelling salesperson problem, MTZ form (H01_the_traveling_salesperson_problem_with_mtz.py). | `examples/03_hard/H01_the_traveling_salesperson_problem_with_mtz.py` | executed |
| [03_hard/h02_capacitated_vehicle_routing_cvrp_with_load](models/03_hard/h02_capacitated_vehicle_routing_cvrp_with_load.py) | Capacitated vehicle routing with load propagation constraints (H02_capacitated_vehicle_routing_cvrp_with_load.py). | `examples/03_hard/H02_capacitated_vehicle_routing_cvrp_with_load.py` | executed |
| [03_hard/h03_unit_commitment](models/03_hard/h03_unit_commitment.py) | Unit commitment of three units over 24 hours with ramping, reserve and minimum up times (H03_unit_commitment.py). | `examples/03_hard/H03_unit_commitment.py` | executed |
| [03_hard/h04_two_stage_stochastic_capacity_planning_with](models/03_hard/h04_two_stage_stochastic_capacity_planning_with.py) | Two-stage capacity planning with its VSS and EVPI (H04_two_stage_stochastic_capacity_planning_with.py). | `examples/03_hard/H04_two_stage_stochastic_capacity_planning_with.py` | executed |
| [03_hard/h05_job_shop_scheduling_with_generalized_disjunctive](models/03_hard/h05_job_shop_scheduling_with_generalized_disjunctive.py) | Three-job job shop, disjunctions in big-M form (H05_job_shop_scheduling_with_generalized_disjunctive.py). | `examples/03_hard/H05_job_shop_scheduling_with_generalized_disjunctive.py` | executed |
| [03_hard/h06_operating_room_surgery_scheduling](models/03_hard/h06_operating_room_surgery_scheduling.py) | Assignment of surgeries to rooms and days, or deferral (H06_operating_room_surgery_scheduling.py). | `examples/03_hard/H06_operating_room_surgery_scheduling.py` | executed |
| [03_hard/h07_optimal_epidemic_control_with_pyomo_dae](models/03_hard/h07_optimal_epidemic_control_with_pyomo_dae.py) | Vaccination policy for an SIR epidemic, an optimal control problem (H07_optimal_epidemic_control_with_pyomo_dae.py). | `examples/03_hard/H07_optimal_epidemic_control_with_pyomo_dae.py` | executed |
| [03_hard/h08_robust_production_planning_bertsimas_sim_budget](models/03_hard/h08_robust_production_planning_bertsimas_sim_budget.py) | Robust production plan with an uncertainty budget (H08_robust_production_planning_bertsimas_sim_budget.py). | `examples/03_hard/H08_robust_production_planning_bertsimas_sim_budget.py` | executed |
| [03_hard/h09_the_pooling_problem](models/03_hard/h09_the_pooling_problem.py) | Haverly's pooling problem, multistart local solves and a global solve (H09_the_pooling_problem.py). | `examples/03_hard/H09_the_pooling_problem.py` | executed |
| [03_hard/h10_benders_decomposition_for_facility_location](models/03_hard/h10_benders_decomposition_for_facility_location.py) | Benders decomposition for capacitated facility location (H10_benders_decomposition_for_facility_location.py). | `examples/03_hard/H10_benders_decomposition_for_facility_location.py` | executed |
| [04_research/r01_optimizing_over_a_trained_neural_network](models/04_research/r01_optimizing_over_a_trained_neural_network.py) | Maximize the output of a trained ReLU network with a MIP (R01_optimizing_over_a_trained_neural_network.py). | `examples/04_research/R01_optimizing_over_a_trained_neural_network.py` | executed |
| [04_research/r02_mixed_integer_optimization_with_constraint_learning](models/04_research/r02_mixed_integer_optimization_with_constraint_learning.py) | Food basket with a learned acceptance constraint (R02_mixed_integer_optimization_with_constraint_learning.py). | `examples/04_research/R02_mixed_integer_optimization_with_constraint_learning.py` | executed |
| [04_research/r03_predict_then_optimize_with_spo](models/04_research/r03_predict_then_optimize_with_spo.py) | Shortest paths with predicted costs: least squares against SPO+ (R03_predict_then_optimize_with_spo.py). | `examples/04_research/R03_predict_then_optimize_with_spo.py` | executed |
| [04_research/r04_two_stage_stochastic_programming_with_mpi](models/04_research/r04_two_stage_stochastic_programming_with_mpi.py) | Farmer's crop planning as a two-stage stochastic LP (R04_two_stage_stochastic_programming_with_mpi.py). | `examples/04_research/R04_two_stage_stochastic_programming_with_mpi.py` | executed |
| [04_research/r05_parameter_estimation_with_uncertainty_using_parmest](models/04_research/r05_parameter_estimation_with_uncertainty_using_parmest.py) | Nonlinear least squares with bootstrap intervals (R05_parameter_estimation_with_uncertainty_using_parmest.py). | `examples/04_research/R05_parameter_estimation_with_uncertainty_using_parmest.py` | executed |
| [04_research/r06_logic_based_modeling](models/04_research/r06_logic_based_modeling.py) | Strip packing of six rectangles, big-M and hull form of the disjunctions (R06_logic_based_modeling.py). | `examples/04_research/R06_logic_based_modeling.py` | executed |
| [04_research/r07_stochastic_day_ahead_bidding_of_a](models/04_research/r07_stochastic_day_ahead_bidding_of_a.py) | Day-ahead bids of a wind farm with a battery (R07_stochastic_day_ahead_bidding_of_a.py). | `examples/04_research/R07_stochastic_day_ahead_bidding_of_a.py` | executed |
| [04_research/r08_battery_arbitrage_with_degradation_costs](models/04_research/r08_battery_arbitrage_with_degradation_costs.py) | Battery arbitrage with a cost for degradation (R08_battery_arbitrage_with_degradation_costs.py). | `examples/04_research/R08_battery_arbitrage_with_degradation_costs.py` | executed |
| [04_research/r09_day_ahead_smart_grid_dispatch_with](models/04_research/r09_day_ahead_smart_grid_dispatch_with.py) | Microgrid dispatch with a battery and three electric cars (R09_day_ahead_smart_grid_dispatch_with.py). | `examples/04_research/R09_day_ahead_smart_grid_dispatch_with.py` | executed |
| [04_research/r10_from_llm_generated_structured_formulations_to](models/04_research/r10_from_llm_generated_structured_formulations_to.py) | Build and solve a model from a structured specification (R10_from_llm_generated_structured_formulations_to.py). | `examples/04_research/R10_from_llm_generated_structured_formulations_to.py` | executed |

## Not translated

- The matplotlib figures and printed tables of the examples.
- The scikit-learn fits in `R01` (neural network), `R02` (logistic regression) and
  `R03` (least squares): the fitted coefficients are stored in `data/`. The SPO+
  training loop of `R03` is translated.
- The brute-force check of the tour in `H01`.
- `source/`: scripts that build the book; they contain no optimization models.
  The code fragments inside `source/chapters` are part of the book text, which is
  not under a permissive licence.

## License

MIT, as the original example code. The copyright notice is kept in
[LICENSE](LICENSE). The programs were rewritten for GAMSPy.
