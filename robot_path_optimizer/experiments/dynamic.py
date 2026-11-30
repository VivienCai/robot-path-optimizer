"""Fixed-deadline replanning experiments with known constant-velocity obstacles."""

import argparse
import json
import operator
import time

import numpy as np

from .static import DEFAULT_WEIGHTS, SHARED_SETTINGS, load_methods
from ..planning.geometry import DEFAULT_FEASIBILITY_TOLERANCE, point_to_segment_distance
from ..planning.objective import (
    boundary_violations,
    pack_path,
    path_length,
    reconstruct_path,
    validate_fixed_endpoints,
)
from ..planning.penalty import run_penalty_schedule
from ..planning.scenarios import static_scenario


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

    def objective(x):
        path = reconstruct_path(scenario, x)
        speed_residuals = np.linalg.norm(np.diff(path, axis=0), axis=1) - travel_limit
        boundary = boundary_violations(scenario, path[1:-1])
        penalty = np.square(np.maximum(speed_residuals, 0.0)).sum()
        penalty += np.square(np.maximum(boundary, 0.0)).sum()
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


def simulate(scenario, optimizer, settings, weights, *, dt=1.0, max_speed=1.5, steps=10):
    """Plan to a fixed deadline with affine obstacles and execute one checked step at a time."""
    steps = operator.index(steps)
    if steps < 1 or not (0 < dt < np.inf and 0 < max_speed < np.inf):
        raise ValueError("Require at least one step, positive finite dt and max_speed.")
    weights = tuple(weights)
    validate_fixed_endpoints(scenario)
    current = np.array(scenario["start"], dtype=float)
    goal = np.array(scenario["goal"], dtype=float)
    initial = _validate_interval(scenario, current, current, (0.0, 0.0), 0.0)
    route = [current.tolist()]
    updates = []
    travelled = 0.0
    clearance = initial["minimum_clearance"]
    max_violation = initial["max_constraint_violation"]
    failed = 0
    reason = "Deadline reached." if initial["feasible"] else "Initial pose failed validation."
    seed = np.linspace(current, goal, steps + 1)

    for tick in range(steps if initial["feasible"] else 0):
        if np.linalg.norm(current - goal) <= DEFAULT_FEASIBILITY_TOLERANCE:
            reason = "Goal reached."
            break

        started = time.perf_counter()
        times = dt * np.arange(tick, steps + 1)
        local = {**scenario, "start": current}
        predictions = _predictions(local, times)
        result = run_penalty_schedule(
            lambda rho: _timed_objective(local, predictions, max_speed * dt, rho),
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
        "feasibility_tolerance": DEFAULT_FEASIBILITY_TOLERANCE,
        "updates": updates,
        **{key: sum(update[key] for update in updates)
           for key in ("iterations", "function_evaluations", "runtime")},
    }


def compare_dynamic(methods, settings, weights=DEFAULT_WEIGHTS):
    """Compare both methods on identical stationary and moving cases."""
    weights = tuple(weights)
    for moving in (False, True):
        scenario = crossing_scenario(moving)
        for method, optimizer in methods.items():
            row = {
                "case": scenario["name"], "method": method,
                "weights": list(weights), "settings": dict(settings),
            }
            if optimizer is None:
                yield {**row, "status": "unavailable", "termination_reason": f"{method} is not integrated"}
                continue
            try:
                result = simulate(scenario, optimizer, settings, weights)
            except (ValueError, ArithmeticError) as error:
                yield {**row, "status": "error", "termination_reason": str(error)}
                continue
            yield {**row, **result, "status": "evaluated"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-iterations", type=int, default=100)
    args = parser.parse_args()
    if args.max_iterations < 0:
        parser.error("--max-iterations must be nonnegative")
    settings = {**SHARED_SETTINGS, "max_iterations": args.max_iterations}
    print(json.dumps(list(compare_dynamic(load_methods(), settings)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
