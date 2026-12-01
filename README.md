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

### Static wall stress tests

```sh
mkdir -p results
python -m robot_path_optimizer.experiments.static --wall-stress > results/static_wall_stress.json
```

| Case | What it stresses | Steepest descent cap | Modified Newton cap |
| --- | --- | ---: | ---: |
| `long_bow` | Smooth, low-curvature path corrections over a long corridor. The 148-unit straight path is feasible and gives a known optimal length. | 35 | 2 |
| `tight_hairpin` | Clearance at two corners and a 1.1-unit gap. The final-path feasibility flag separates usable paths from small clearance misses. | 18 | 1 |
| `dense_switchbacks` | Three alternating barriers and 24 intermediate waypoints, which increase the size of the finite-difference Hessian. | 45 | 1 |

Caps are accepted updates per penalty stage. They were calibrated in trial
runs to give similar actual objective-call counts within each case. The
runner reports the actual counts, since stopping and backtracking can vary.
Use `--wall-stress --max-iterations 10` to compare at one shared update cap
instead. All stress runs share the same starting path, penalty schedule,
and 0.05-unit planning buffer within each solver pair.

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

### Wall-course comparison

```sh
mkdir -p results
python -m robot_path_optimizer.experiments.dynamic --wall-course --max-iterations 10 > results/horizontal_patrol_course.json
```

Three thick rectangular walls project from alternating sides of a 20 × 13
map. The robot starts at `(1, 6)`, goes below the first barrier to reach
the required station at `(8, 9.65)`, and then plans to `(19, 6)` via
the remaining barriers. A run counts as complete only after reaching both
targets in order. The simulation clock and the moving obstacles continue
from the station arrival time.

Both solvers use the same rough seeds. The station deadline is 5 ticks, and
the total mission deadline is 12 ticks. Each tick is 3.5 s, the speed limit
is 1.38 units/s, and the planning buffer is 0.07 units.

| Case | Traffic |
| --- | --- |
| `wall_course_walls_only` | The alternating barriers require two large changes in heading. |
| `wall_course_staggered` | One circle patrols left and right above the middle barrier. The other moves vertically near the exit. |
| `wall_course_delayed` | The same circles follow the same tracks one tick (3.5 s) later. |

Optional `walls` entries contain the lower-left and upper-right corners of
each solid rectangle. The planner penalizes insufficient distance from the
full robot-center segment to the wall's surface. Execution requires a
center-to-wall distance of at least 0.30 units, which gives the robot's edge
0.10 units of clearance. It also checks circular traffic over each full
time interval. The planner optimizes each leg's waypoints from its rough
polyline. The run report records station arrival time and final mission
completion separately. Replaying the walls-only route on the same clock
shows that each moving circle obstructs it in both traffic schedules.

### Long-course slalom comparison

```sh
mkdir -p results
python -m robot_path_optimizer.experiments.dynamic --slalom --max-iterations 10 > results/slalom_comparison.json
```

All three cases use a 16 × 10 map, two fixed islands, and the same 14-unit
straight-line seed. The robot replans every 2 s, has a 20 s deadline, and can
travel at up to 1.225 units/s. Both solvers use the same planning settings.

| Case | Layout and timing |
| --- | --- |
| `slalom_fixed` | The west and east discs are parked at their 4 s and 12 s positions, respectively, creating a stationary slalom around all four obstacles. |
| `slalom_staggered` | Two movers travel in opposite directions and obstruct the seed at different points, leaving room to steer below the first and above the second. |
| `slalom_delayed` | The same movers follow the same trajectories 2 s later. |

The slalom uses a 0.03-unit buffer in the penalized planning objective.
It adds 0.03 units to the planning clearance and wall inset and subtracts
0.03 units from planned travel per step. The execution validator applies the
physical limits, including the original 0.1-unit obstacle clearance. This
gives the soft-penalty solver room for small numerical shortfalls.

Compare completion, route shape, minimum clearance, and distance. The fixed
case shows the detour in a map with four parked obstacles. The staggered and
delayed cases isolate the effect of crossing timing.

### Pathfinding demo

```sh
mkdir -p results
python -m robot_path_optimizer.experiments.dynamic --detour-demo --max-iterations 10 > results/detour_demo.json
```

A slow-moving obstacle blocks the straight route throughout the time window
in which the robot could reach the midpoint and still make the 10-second
deadline at 1.5 units/s. This case shows whether each solver finds and
executes a spatial detour. Use the three-obstacle benchmark below to compare
how changes in crossing times affect waiting and goal completion.

### Three-obstacle timing benchmark

```sh
mkdir -p results
python -m robot_path_optimizer.experiments.dynamic --multi-obstacle --max-iterations 10 > results/multi_obstacle_quick.json
```

The three cases share the same 10 × 10 map, start, goal, robot, fixed island,
and planning settings. The island limits upward detours near the middle of
the map. Two other obstacles cross the direct route in opposite directions at
`x = 3.2` and `x = 7.0`. The scenarios are defined in
`robot_path_optimizer/planning/scenarios.py`.

| Case | Crossing schedule | What to compare |
| --- | --- | --- |
| `multi_obstacle_parked` | Both movers stay at their staggered starting positions | Baseline with the same initial layout as the staggered case. |
| `multi_obstacle_early` | Crossings at 1 s and 5 s | How advancing both trajectories changes the route and wait decisions. |
| `multi_obstacle_staggered` | Crossings at 3 s and 7 s | How the planner responds when both crossings conflict with the straight-line seed. |

Compare goal completion before comparing distance, then inspect minimum
clearance and the timestamps of any waits or stops. A short partial route can
indicate a failed run. The staggered case has a hand-built reference detour
that reaches the goal safely in 9 s, checked by the dynamic scenario tests.
Both solvers start from the same straight-line seed.
Omit `--max-iterations 10` to repeat the comparison
with the default budget of 100 iterations per penalty stage.
