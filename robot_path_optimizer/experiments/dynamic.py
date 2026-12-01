"""Fixed-deadline replanning experiments with known constant-velocity obstacles."""

import argparse
import json
import operator
import time

import numpy as np

from .static import DEFAULT_WEIGHTS, SHARED_SETTINGS, load_methods
from ..planning.geometry import (
    DEFAULT_FEASIBILITY_TOLERANCE, path_wall_distances, point_to_segment_distance, wall_bounds,
)
from ..planning.objective import (
    boundary_violations,
    pack_path,
    path_length,
    reconstruct_path,
    validate_fixed_endpoints,
)
from ..planning.penalty import run_penalty_schedule
from ..planning.scenarios import (
    WALL_COURSE_TICK, detour_demo_scenario, multi_obstacle_scenario, resample_polyline, slalom_scenario,
    static_scenario, wall_course_scenario,
)


SLALOM_SIMULATION = {"dt": 2.0, "max_speed": 1.225, "planning_buffer": 0.03}
WALL_COURSE_SIMULATION = {
    "dt": WALL_COURSE_TICK, "max_speed": 1.38, "steps": 12, "station_steps": 5,
    "planning_buffer": 0.07,
}


def crossing_scenario(moving=True):
    """Create matched cases that differ only in the obstacle's velocity."""
    scenario = static_scenario()
    speed = 0.75 if moving else 0.0
    scenario.update(
        name="crossing_obstacle" if moving else "stationary_control",
        obstacles=[{
            "name": "crossing obstacle",
            "radius": 1.0,
            "position_at": lambda t: np.array([5.0, 2.0 + speed * t]),
        }],
    )
    return scenario


def _predictions(scenario, times):
    """Sample affine obstacle trajectories at the planning clock ticks."""
    predictions = []
    for obstacle in scenario["obstacles"]:
        radius = float(obstacle["radius"])
        centres = np.array([obstacle["position_at"](t) for t in times], dtype=float)
        if not (0 < radius < np.inf):
            raise ValueError("Obstacle radius must be finite and positive.")
        if centres.shape != (len(times), 2) or not np.isfinite(centres).all():
            raise ValueError("Obstacle positions must be finite 2D points.")
        predictions.append((radius, centres))
    return predictions


def _timed_objective(scenario, predictions, travel_limit, rho):
    margin = scenario["robot_radius"] + scenario["safety_margin"]
    origin = np.zeros(2)
    walls = wall_bounds(scenario)

    def objective(x):
        path = reconstruct_path(scenario, x)
        speed_residuals = np.linalg.norm(np.diff(path, axis=0), axis=1) - travel_limit
        boundary = boundary_violations(scenario, path[1:-1])
        penalty = np.square(np.maximum(speed_residuals, 0.0)).sum()
        penalty += np.square(np.maximum(boundary, 0.0)).sum()
        if len(walls):
            wall_residuals = margin - path_wall_distances(path, walls)
            penalty += np.square(np.maximum(wall_residuals, 0.0)).sum()
        for radius, centres in predictions:
            relative = path - centres
            for start, end in zip(relative[:-1], relative[1:]):
                residual = radius + margin - point_to_segment_distance(origin, start, end)
                penalty += max(0.0, residual)**2
        return float(path_length(path) + rho * penalty)

    return objective


def validate_motion(scenario, start, end, t0, t1, max_speed):
    """Check one motion interval independently of the planner.

    Robot and obstacle positions must be affine within the interval.
    Clearance is measured between the two physical edges.
    """
    duration = t1 - t0
    if not (0 < duration < np.inf and 0 < max_speed < np.inf):
        raise ValueError("Motion requires a positive finite duration and speed limit.")
    return _validate_interval(scenario, start, end, (t0, t1), max_speed * duration)


def _validate_interval(scenario, start, end, times, travel_limit):
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    boundary = boundary_violations(scenario, [start, end]).max()
    distance = float(np.hypot(*(end - start)))
    if not np.isfinite([boundary, distance, travel_limit]).all():
        raise FloatingPointError("Motion bounds and distance must be finite.")
    speed_residual = distance - travel_limit
    clearance = float("inf")
    walls = wall_bounds(scenario)
    if len(walls):
        distances = path_wall_distances(np.array([start, end]), walls)
        if not np.isfinite(distances).all():
            raise FloatingPointError("Wall clearance must be finite.")
        clearance = float(distances.min()) - scenario["robot_radius"]
    for radius, centres in _predictions(scenario, times):
        first, last = np.array([start, end]) - centres
        delta = last - first
        squared = np.dot(delta, delta)
        projection = -np.dot(first, delta)
        if not np.isfinite([squared, projection]).all():
            raise FloatingPointError("Collision projection must be finite.")
        # Clamp the numerator first so division stays within [0, 1].
        fraction = np.clip(projection, 0, squared) / squared if squared else 0.0
        separation = np.hypot(*(first + fraction * delta))
        separation -= radius + scenario["robot_radius"]
        if not np.isfinite(separation):
            raise FloatingPointError("Collision separation must be finite.")
        clearance = min(clearance, float(separation))
    violation = float(max(0.0, boundary, speed_residual, scenario["safety_margin"] - clearance))
    return {
        "feasible": bool(violation <= DEFAULT_FEASIBILITY_TOLERANCE),
        "distance": distance,
        "minimum_clearance": clearance,
        "max_constraint_violation": violation,
    }


def simulate(
    scenario, optimizer, settings, weights, *, dt=1.0, max_speed=1.5, steps=10,
    planning_buffer=0.0, start_time=0.0,
):
    """Execute checked motions with an optional buffer on the soft planning constraints."""
    steps = operator.index(steps)
    if steps < 1 or not (0 < dt < np.inf and 0 < max_speed < np.inf):
        raise ValueError("Require at least one step, positive finite dt and max_speed.")
    deadline = start_time + steps * dt
    if not 0 <= start_time < deadline < np.inf:
        raise ValueError("Simulation start and deadline must be finite and increasing.")
    travel_limit = max_speed * dt
    if not 0 <= planning_buffer < travel_limit:
        raise ValueError("Planning buffer must be nonnegative and below the per-step travel limit.")
    weights = tuple(weights)
    validate_fixed_endpoints(scenario)
    current = np.array(scenario["start"], dtype=float)
    goal = np.array(scenario["goal"], dtype=float)
    initial = _validate_interval(scenario, current, current, (start_time, start_time), 0.0)
    route = [current.tolist()]
    updates = []
    travelled = 0.0
    clearance = initial["minimum_clearance"]
    max_violation = initial["max_constraint_violation"]
    failed = 0
    reason = "Deadline reached." if initial["feasible"] else "Initial pose failed validation."
    seed_via = tuple(scenario.get("seed_via", ()))
    seed = (
        resample_polyline([current, *seed_via, goal], steps + 1)
        if seed_via else np.linspace(current, goal, steps + 1)
    )

    for tick in range(steps if initial["feasible"] else 0):
        if np.linalg.norm(current - goal) <= DEFAULT_FEASIBILITY_TOLERANCE:
            reason = "Goal reached."
            break

        started = time.perf_counter()
        times = start_time + dt * np.arange(tick, steps + 1)
        local = {**scenario, "start": current}
        predictions = _predictions(local, times)
        planning_scenario = {**local, "safety_margin": local["safety_margin"] + planning_buffer}
        result = run_penalty_schedule(
            lambda rho: _timed_objective(
                planning_scenario, predictions, travel_limit - planning_buffer, rho,
            ),
            optimizer, pack_path(seed), settings, weights,
        )
        plan = reconstruct_path(local, result["x"])
        planning_time = time.perf_counter() - started
        candidate = validate_motion(local, current, plan[1], times[0], times[1], max_speed)
        action = "move"
        end = plan[1]
        if not candidate["feasible"] or not result["schedule_completed"]:
            failed += 1
            action = "wait"
            end = current
            motion = validate_motion(local, current, end, times[0], times[1], max_speed)
            if not motion["feasible"]:
                action = "stop"
                reason = "Planned segment failed validation and waiting was unsafe."
        else:
            motion = candidate

        updates.append({
            "time": float(times[0]),
            "action": action,
            "planning_time": planning_time,
            "planned_segment_violation": candidate["max_constraint_violation"],
            "waiting_violation": motion["max_constraint_violation"] if action != "move" else None,
            "iterations": result["iterations"],
            "function_evaluations": result["function_evaluations"],
            "runtime": result["runtime"],
            "termination_reason": result["termination_reason"],
        })
        if action == "stop":
            break
        travelled += motion["distance"]
        clearance = min(clearance, motion["minimum_clearance"])
        max_violation = max(max_violation, motion["max_constraint_violation"])
        current = end
        route.append(current.tolist())
        if action == "move":
            seed = plan[1:]
        elif seed_via:
            seed = np.vstack([current, plan[2:]])
        else:
            seed = np.linspace(current, goal, steps - tick)

    reached = initial["feasible"] and bool(
        np.linalg.norm(current - goal) <= DEFAULT_FEASIBILITY_TOLERANCE
    )
    return {
        "goal_reached_without_collision": reached,
        "termination_reason": "Goal reached." if reached else reason,
        "distance_travelled": travelled,
        "minimum_clearance": clearance if np.isfinite(clearance) else None,
        "max_constraint_violation": max_violation,
        "failed_replans": failed,
        "route": route,
        "dt": dt,
        "max_speed": max_speed,
        "deadline": deadline,
        "planning_buffer": planning_buffer,
        "feasibility_tolerance": DEFAULT_FEASIBILITY_TOLERANCE,
        "updates": updates,
        **{key: sum(update[key] for update in updates)
           for key in ("iterations", "function_evaluations", "runtime")},
    }


def simulate_via_station(
    scenario, optimizer, settings, weights, *, station_steps, steps=12, dt=1.0,
    max_speed=1.5, planning_buffer=0.0,
):
    """Reach a fixed station before planning to the goal on the same clock."""
    steps, station_steps = operator.index(steps), operator.index(station_steps)
    if not 0 < station_steps < steps:
        raise ValueError("The station deadline must leave at least one step for the final leg.")
    station = np.asarray(scenario["station"], dtype=float)
    options = {"dt": dt, "max_speed": max_speed, "planning_buffer": planning_buffer}
    weights = tuple(weights)
    first_leg = {**scenario, "goal": station, "seed_via": scenario.get("seed_to_station", ())}
    first = simulate(first_leg, optimizer, settings, weights, steps=station_steps, **options)
    reached_station = first["goal_reached_without_collision"]
    elapsed_steps = len(first["route"]) - 1
    station_time = elapsed_steps * dt if reached_station else None
    mission = {
        **first,
        "deadline": steps * dt,
        "station": station.tolist(),
        "station_reached": reached_station,
        "station_time": station_time,
        "station_deadline": station_steps * dt,
    }
    if not reached_station:
        mission["termination_reason"] = f"Station not reached. {first['termination_reason']}"
        return mission

    second_leg = {**scenario, "start": first["route"][-1]}
    second = simulate(
        second_leg, optimizer, settings, weights,
        steps=steps - elapsed_steps, start_time=station_time, **options,
    )
    clearances = [r["minimum_clearance"] for r in (first, second) if r["minimum_clearance"] is not None]
    return {
        **mission,
        "goal_reached_without_collision": second["goal_reached_without_collision"],
        "termination_reason": second["termination_reason"],
        "route": first["route"] + second["route"][1:],
        "updates": first["updates"] + second["updates"],
        "minimum_clearance": min(clearances, default=None),
        "max_constraint_violation": max(first["max_constraint_violation"], second["max_constraint_violation"]),
        **{key: first[key] + second[key] for key in (
            "distance_travelled", "failed_replans", "iterations", "function_evaluations", "runtime",
        )},
    }


def compare_dynamic(methods, settings, weights=DEFAULT_WEIGHTS, *, scenarios=None, simulation=None):
    """Run each method on the same scenarios and simulation settings."""
    weights = tuple(weights)
    simulation = {} if simulation is None else simulation
    if scenarios is None:
        scenarios = (crossing_scenario(False), crossing_scenario(True))
    for scenario in scenarios:
        for method, optimizer in methods.items():
            row = {
                "case": scenario["name"], "method": method,
                "weights": list(weights), "settings": dict(settings),
            }
            if optimizer is None:
                yield {**row, "status": "unavailable", "termination_reason": f"{method} is not integrated"}
                continue
            try:
                runner = simulate_via_station if "station" in scenario else simulate
                result = runner(scenario, optimizer, settings, weights, **simulation)
            except (ValueError, ArithmeticError) as error:
                yield {**row, "status": "error", "termination_reason": str(error)}
                continue
            yield {**row, **result, "status": "evaluated"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-iterations", type=int, default=100)
    scenario_group = parser.add_mutually_exclusive_group()
    scenario_group.add_argument(
        "--multi-obstacle", action="store_true",
        help="Run the parked, early, and staggered three-obstacle cases.",
    )
    scenario_group.add_argument(
        "--detour-demo", action="store_true",
        help="Run the slow crossing that forces a geometric detour.",
    )
    scenario_group.add_argument(
        "--slalom", action="store_true",
        help="Compare parked obstacles, staggered crossings, and delayed crossings on a longer map.",
    )
    scenario_group.add_argument(
        "--wall-course", action="store_true",
        help="Run a required station stop and final goal through walls and optional circular traffic.",
    )
    args = parser.parse_args()
    if args.max_iterations < 0:
        parser.error("--max-iterations must be nonnegative")
    settings = {**SHARED_SETTINGS, "max_iterations": args.max_iterations}
    scenarios = None
    simulation = None
    if args.multi_obstacle:
        scenarios = [multi_obstacle_scenario(case) for case in ("parked", "early", "staggered")]
    elif args.detour_demo:
        scenarios = [detour_demo_scenario()]
    elif args.slalom:
        scenarios = [slalom_scenario(case) for case in ("fixed", "staggered", "delayed")]
        simulation = SLALOM_SIMULATION
    elif args.wall_course:
        scenarios = [
            wall_course_scenario(case) for case in ("walls_only", "staggered", "delayed")
        ]
        simulation = WALL_COURSE_SIMULATION
    rows = compare_dynamic(load_methods(), settings, scenarios=scenarios, simulation=simulation)
    print(json.dumps(list(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
