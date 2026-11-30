# robot-path-optimizer
For SYDE 411. Robot path planning with steepest descent and modified Newton, including dynamic obstacle avoidance.

## Run locally

From the repository root, set up a Python environment (macOS or Linux):

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Activate `.venv` again when you open a new terminal. To plan a route around a
fixed obstacle with both solvers and draw the results:

```sh
python main.py --method both --max-iterations 10
```

On macOS, run `open figures/static_demo` (or browse to that folder in your file
manager). `steepest_descent_final_path.png` and `modified_newton_final_path.png`
show the starting route and each solver's final route. The full report is in
`results/static_demo/comparison.json`. Check `Feasible:` in the terminal to see
whether the final route passed the independent obstacle and boundary checks.
Ten updates per penalty stage is a quick demo budget, not a convergence test.
See the [static demo guide](docs/static-demo.md) for output options and how to regenerate
plots from a saved report.

To run the automated checks:

```sh
python -m unittest discover -v
```

## Repository layout

| Path | What lives there |
| --- | --- |
| `main.py` | Launcher for the static demo. |
| `robot_path_optimizer/static_demo.py` | Runs the demo and saves its report and plots. |
| `robot_path_optimizer/optimizers/` | Steepest descent and modified Newton. |
| `robot_path_optimizer/planning/` | Scenarios, collision checks, the path objective, and penalty stages. |
| `robot_path_optimizer/experiments/` | Static and moving-obstacle comparisons. |
| `robot_path_optimizer/visualization.py` | Path plots and solver histories. |
| `tests/` | Automated checks. |
| `docs/` | Demo instructions. |
| `results/` and `figures/` | Generated reports and plots at the repository root; ignored by Git. |

## Shared optimizer interface

Both optimizer modules expose `optimize(objective, x0, settings) -> result`.
For the static example, `x0` is a flat NumPy array of 40 intermediate
coordinates, in waypoint order. `objective(x)` inserts the fixed start and
goal and returns a scalar. `settings` is a dictionary of numerical settings.
The result dictionary contains `x`, `objective_history`, `iterations`,
`runtime`, `function_evaluations`, and `termination_reason`.

### Shared numerical settings

Use the same names and defaults for steepest descent and modified Newton:

| Setting | Default | Meaning |
| --- | ---: | --- |
| `fd_step` | `1e-6` | Absolute perturbation for the central-difference gradient. |
| `grad_tol` | `1e-6` | Stop when the Euclidean gradient norm is at or below this value. |
| `max_iterations` | `1000` | Maximum number of accepted updates. |
| `initial_step` | `1.0` | Starting step size for each line search. |
| `backtrack_factor` | `0.5` | Multiply a rejected step size by this factor. |
| `armijo_c` | `1e-4` | Armijo sufficient-decrease constant. |
| `max_line_search_steps` | `30` | Maximum number of trials per line search. |

For a controlled comparison, pass all seven settings explicitly with identical
values to both optimizers, even when using the defaults above. Document and
pass Newton-specific settings, such as Hessian regularization, separately.

## Static scenario

To check the seed paths without running either optimizer:

```python
from robot_path_optimizer.planning.geometry import validate_path
from robot_path_optimizer.planning.scenarios import initial_path, static_scenario, straight_line_path

scenario = static_scenario()
path = initial_path(scenario)
x0 = path[1:-1].flatten()
print(validate_path(scenario, path))
print(validate_path(scenario, straight_line_path(scenario)))
```

The validator checks each segment against every obstacle and checks the map
bounds for all waypoints. It also checks that the path begins and ends at the
scenario's fixed endpoints and reports the maximum coordinate error as
`max_endpoint_error`. All checks use an absolute feasibility tolerance of
`1e-9` by default, which is included in the report.
For obstacle penalties, call
`geometry.point_to_segment_distance(obstacle_centre, segment_start, segment_end)`.

## Integration order

1. Jeffrey's geometry feeds into Athithiya's objective.
2. Athithiya's objective feeds into Vivien's steepest descent optimizer and Alena's modified Newton optimizer.
3. The optimized paths feed into Jennifer's plots.
4. Everyone checks the first static example together.
5. Add moving obstacles and replanning after the static example works.

## Visualization

`robot_path_optimizer/visualization.py` provides `plot_path(scenario, path, initial_path=...)` for map and path comparisons, and `plot_objective_history(...)` for objective value by iteration. Run `python -m robot_path_optimizer.visualization` to create example plots under `figures/`. The paths and objective history are illustrative dummy data for a plotting smoke test; replace them with validated optimizer results before reporting findings.

## Static comparison

Run `python -m robot_path_optimizer.experiments.static --max-iterations 10`
for a short baseline run.
Omit the iteration override for the default budget, or add `--variants`
for one-factor variations in the seed, waypoint count, obstacle position,
and penalty weights. The runner emits JSON to standard output with shared
settings, independently checked feasibility, and solver metrics per stage.
A method whose module is absent is recorded as unavailable.
Use the final path's feasibility flag in comparisons and plots. Finite
quadratic penalties can leave a shorter final path with a clearance violation,
even after more iterations. When this happens, `feasible_fallback` gives the
shortest independently validated seed or stage result, if one exists.

## Moving-obstacle comparison

Run the moving-obstacle simulation locally for matched stationary and
crossing-obstacle cases:

```sh
mkdir -p results
python -m robot_path_optimizer.experiments.dynamic --max-iterations 10 > results/dynamic_comparison.json
```

This command saves JSON, not an animation. Inspect `route` for the robot's
executed positions and `updates` for its move, wait, and stop decisions.
The experiment assumes known constant-velocity
obstacle trajectories over each clock interval. The planner assigns one second
per segment by default and limits the robot to 1.5 distance units per second.
It checks the next motion over the full interval before executing it, then
replans from the resulting state. The deadline stays fixed, so the remaining
planning horizon shrinks after each step. A rejected motion leads to a checked wait
or a stop if waiting is unsafe. JSON includes the executed route, clearance,
failed replans, and planning time for each update.
