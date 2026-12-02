"""Controlled static comparisons using the shared optimizer interface."""

import argparse
import importlib
import json

import numpy as np

from ..planning.geometry import validate_path
from ..planning.objective import pack_path, path_length, reconstruct_path
from ..planning.penalty import optimize_static
from ..planning.scenarios import initial_path, static_scenario, static_wall_pattern, straight_line_path


SHARED_SETTINGS = {
    "fd_step": 1e-6,
    "grad_tol": 1e-6,
    "max_iterations": 1000,
    "initial_step": 1.0,
    "backtrack_factor": 0.5,
    "armijo_c": 1e-4,
    "max_line_search_steps": 30,
}
DEFAULT_WEIGHTS = (10.0, 100.0, 1000.0)
WALL_PATTERN_BUFFER = 0.05
STRESS_ITERATION_CAPS = {
    "long_bow": {"steepest_descent": 35, "modified_newton": 2},
    "tight_hairpin": {"steepest_descent": 18, "modified_newton": 1},
    "dense_switchbacks": {"steepest_descent": 45, "modified_newton": 1},
}


def load_methods():
    """Load available methods and retain a status slot for pending integrations."""
    methods = {}
    for name in ("steepest_descent", "modified_newton"):
        module_name = f"robot_path_optimizer.optimizers.{name}"
        try:
            methods[name] = importlib.import_module(module_name).optimize
        except ModuleNotFoundError as error:
            if error.name != module_name:
                raise
            methods[name] = None
    return methods


def _resample_seed(seed, waypoint_count):
    """Keep direction changes and allocate extra samples by segment length."""
    steps = np.diff(seed, axis=0)
    directions = steps / np.linalg.norm(steps, axis=1, keepdims=True)
    bends = np.any(np.abs(np.diff(directions, axis=0)) > 1e-12, axis=1)
    vertices = seed[np.r_[True, bends, True]]
    lengths = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
    extra_points = waypoint_count + 2 - len(vertices)
    if extra_points < 0:
        raise ValueError("Waypoint count is too small to preserve all seed bends.")
    shares = extra_points * lengths / lengths.sum()
    extra_per_segment = shares.astype(int)
    remainder = extra_points - extra_per_segment.sum()
    largest_remainders = np.argsort(-(shares - extra_per_segment), kind="stable")
    extra_per_segment[largest_remainders[:remainder]] += 1
    segments = [
        np.linspace(start, end, extra + 2)[1:]
        for start, end, extra in zip(vertices[:-1], vertices[1:], extra_per_segment)
    ]
    return np.vstack((vertices[:1], *segments))


def static_cases(include_variants=False):
    """Yield a baseline and optional one-factor variations."""
    scenario = static_scenario()
    seed = initial_path(scenario)
    yield "baseline", scenario, seed, DEFAULT_WEIGHTS
    if include_variants:
        yield "straight_seed", scenario, straight_line_path(scenario), DEFAULT_WEIGHTS
        for count in (10, 40):
            yield f"waypoints_{count}", scenario, _resample_seed(seed, count), DEFAULT_WEIGHTS
        shifted = static_scenario()
        shifted["obstacles"][0]["position_at"] = lambda _time: np.array([5.0, 4.5])
        yield "shifted_obstacle", shifted, seed, DEFAULT_WEIGHTS
        yield "higher_weights", scenario, seed, (100.0, 1000.0, 10000.0)


def wall_stress_cases():
    """Yield a smooth bow, a tight hairpin, and a dense switchback seed."""
    bow = static_wall_pattern("long_bow")
    fraction = np.linspace(0.0, 1.0, 12)
    seed = bow["start"] + fraction[:, None] * (bow["goal"] - bow["start"])
    seed[1:-1, 1] += 13.5 * np.sin(np.pi * fraction[1:-1])
    yield bow["name"], bow, seed, DEFAULT_WEIGHTS

    specs = (
        ("tight_hairpin", 10, [(5.9, 2.95), (6.6, 3.03), (9.45, 3.03), (10.1, 2.95)]),
        ("dense_switchbacks", 24, [(4.6, 3.96), (6.65, 3.96), (10.6, 10.05),
                                   (12.8, 10.05), (16.6, 4.1), (18.8, 4.1)]),
    )
    for name, waypoint_count, bends in specs:
        scenario = static_wall_pattern(name)
        vertices = np.array([scenario["start"], *bends, scenario["goal"]])
        yield name, scenario, _resample_seed(vertices, waypoint_count), DEFAULT_WEIGHTS


def _stage_summary(stage):
    return {key: value for key, value in stage.items() if key != "x"}


def _feasible_fallback(scenario, seed, result):
    """Find the shortest validated seed or earlier stage when the final path fails."""
    validation = result["validation"]
    if validation["feasible"]:
        return None
    best = None
    candidates = [(None, seed)]
    for stage in result["stages"]:
        x = stage["x"]
        if stage["objective_history"] and x.shape == result["x"].shape and np.isfinite(x).all():
            candidates.append((stage["rho"], reconstruct_path(scenario, x)))
    for rho, path in candidates:
        if not validate_path(scenario, path, tolerance=validation["tolerance"])["feasible"]:
            continue
        length = path_length(path)
        if best is None or length < best["path_length"]:
            best = {
                "source": "seed" if rho is None else "stage",
                "rho": rho,
                "path_length": length,
                "path": path.tolist(),
            }
    return best


def compare_static(cases, methods, settings, *, planning_buffer=0.0):
    """Run each method on the same cases and preserve all reported outcomes."""
    for name, scenario, seed, weights in cases:
        weights = tuple(weights)
        x0 = pack_path(seed)
        for method, optimizer in methods.items():
            row = {
                "case": name, "method": method, "weights": list(weights),
                "settings": dict(settings), "initial_path": seed.tolist(),
                "planning_buffer": planning_buffer,
            }
            if optimizer is None:
                yield {**row, "status": "unavailable", "termination_reason": f"{method} is not integrated"}
                continue
            try:
                result = optimize_static(
                    scenario, optimizer, x0, settings, weights, planning_buffer=planning_buffer,
                )
                fallback = _feasible_fallback(scenario, seed, result)
            except (ValueError, ArithmeticError) as error:
                yield {**row, "status": "error", "termination_reason": str(error)}
                continue
            validation = result["validation"]
            path = result["path"]
            clearance = validation["minimum_clearance"]
            yield {
                **row,
                "status": "evaluated" if result["schedule_completed"] else "incomplete_schedule",
                "goal_reached_without_collision": validation["feasible"],
                "path_length": path_length(path),
                "minimum_clearance": clearance if np.isfinite(clearance) else None,
                "max_constraint_violation": max(
                    validation["max_obstacle_violation"], validation["max_boundary_violation"]
                ),
                "feasibility_tolerance": validation["tolerance"],
                "iterations": result["iterations"],
                "function_evaluations": result["function_evaluations"],
                "runtime": result["runtime"],
                "termination_reason": result["termination_reason"],
                "path": path.tolist(),
                "feasible_fallback": fallback,
                "stages": [_stage_summary(stage) for stage in result["stages"]],
            }


def compare_wall_stress(methods):
    """Use preset update caps calibrated to comparable objective-call counts."""
    for case in wall_stress_cases():
        for method, optimizer in methods.items():
            settings = {**SHARED_SETTINGS, "max_iterations": STRESS_ITERATION_CAPS[case[0]][method]}
            yield from compare_static(
                [case], {method: optimizer}, settings, planning_buffer=WALL_PATTERN_BUFFER,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases_group = parser.add_mutually_exclusive_group()
    cases_group.add_argument("--variants", action="store_true", help="include one-factor variations")
    cases_group.add_argument("--wall-stress", action="store_true", help="compare wall layouts under stress")
    parser.add_argument(
        "--max-iterations", type=int,
        help="shared update cap per stage (wall stress uses matched-work presets when omitted)",
    )
    args = parser.parse_args()
    if args.max_iterations is not None and args.max_iterations < 0:
        parser.error("--max-iterations must be nonnegative")
    methods = load_methods()
    if args.wall_stress and args.max_iterations is None:
        rows = compare_wall_stress(methods)
    else:
        settings = dict(SHARED_SETTINGS)
        if args.max_iterations is not None:
            settings["max_iterations"] = args.max_iterations
        cases = wall_stress_cases() if args.wall_stress else static_cases(args.variants)
        planning_buffer = WALL_PATTERN_BUFFER if args.wall_stress else 0.0
        rows = compare_static(cases, methods, settings, planning_buffer=planning_buffer)
    print(json.dumps(list(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
