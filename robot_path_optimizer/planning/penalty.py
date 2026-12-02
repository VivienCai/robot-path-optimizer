"""Sequential fixed-weight solves for exterior penalty objectives."""

import numpy as np

from .geometry import validate_path
from .objective import make_objective, reconstruct_path


def run_penalty_schedule(objective_factory, optimizer, x0, settings, weights):
    """Run increasing weights, retaining separate histories and solver totals."""
    weights = np.asarray(tuple(weights))
    if (
        weights.ndim != 1
        or weights.size == 0
        or weights.dtype.kind not in "iuf"
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or np.any(weights[1:] <= weights[:-1])
    ):
        raise ValueError("Penalty weights must be a nonempty, strictly increasing sequence of finite nonnegative numbers.")

    x = np.asarray(x0)
    if (
        x.ndim != 1 or x.dtype.kind not in "iuf" or not np.isfinite(x).all()
    ):
        raise ValueError("x0 must be a flat vector of finite real numbers.")
    x = x.astype(float, copy=True)

    stages = []
    completed = True
    for weight in weights:
        rho = float(weight)
        result = optimizer(objective_factory(rho), x.copy(), dict(settings))
        stages.append({
            **result,
            "rho": rho,
            "x": np.array(result["x"], copy=True),
            "objective_history": list(result["objective_history"]),
        })
        candidate = stages[-1]["x"]
        if (
            not stages[-1]["objective_history"]
            or candidate.shape != x.shape
            or not np.isfinite(candidate).all()
        ):
            completed = False
            break
        x = candidate

    return {
        "x": x.copy(),
        "stages": stages,
        "iterations": sum(stage["iterations"] for stage in stages),
        "function_evaluations": sum(stage["function_evaluations"] for stage in stages),
        "runtime": sum(stage["runtime"] for stage in stages),
        "termination_reason": stages[-1]["termination_reason"],
        "schedule_completed": completed,
    }


def optimize_static(scenario, optimizer, x0, settings, weights, *, planning_buffer=0.0):
    """Solve a static scenario and validate the resulting path independently."""
    if not 0 <= planning_buffer < np.inf:
        raise ValueError("Planning buffer must be finite and nonnegative.")
    planning_scenario = {
        **scenario, "safety_margin": float(scenario["safety_margin"]) + planning_buffer,
    }
    result = run_penalty_schedule(
        lambda rho: make_objective(planning_scenario, rho), optimizer, x0, settings, weights
    )
    path = reconstruct_path(scenario, result["x"])
    return {**result, "path": path, "validation": validate_path(scenario, path)}
