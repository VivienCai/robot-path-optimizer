"""Path representation and map-boundary constraints for optimization."""

import numpy as np

from geometry import DEFAULT_FEASIBILITY_TOLERANCE


def _points(values, name, minimum_count=0):
    points = np.asarray(values, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < minimum_count:
        raise ValueError(f"{name} must have shape (n, 2) with n >= {minimum_count}.")
    if not np.isfinite(points).all():
        raise ValueError(f"{name} coordinates must be finite.")
    return points


def _endpoints(scenario):
    return _points([scenario["start"], scenario["goal"]], "Scenario endpoints", 2)


def pack_path(path):
    """Copy the intermediate waypoints into a flat vector in x, y order."""
    return _points(path, "Path", 2)[1:-1].flatten()


def reconstruct_path(scenario, x):
    """Insert the scenario's fixed start and goal around the flat waypoints."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size % 2:
        raise ValueError("x must be a flat vector with an even number of coordinates.")
    if not np.isfinite(x).all():
        raise ValueError("x coordinates must be finite.")
    endpoints = _endpoints(scenario)
    return np.vstack((endpoints[:1], x.reshape(-1, 2), endpoints[1:]))


def path_length(path):
    """Return the sum of Euclidean lengths of consecutive path segments."""
    path = _points(path, "Path", 2)
    dx, dy = np.diff(path, axis=0).T
    return float(np.hypot(dx, dy).sum())


def boundary_violations(scenario, waypoints):
    """Return signed residuals (left, right, bottom, top) per waypoint.

    A positive residual means the waypoint violates that constraint.
    Pass only the intermediate waypoints when evaluating optimizer variables.
    """
    waypoints = _points(waypoints, "Waypoints")
    width, height, radius, safety_margin = (
        float(scenario[key]) for key in ("width", "height", "robot_radius", "safety_margin")
    )
    if not np.isfinite([width, height, radius, safety_margin]).all():
        raise ValueError("Map dimensions, robot radius, and safety margin must be finite.")
    if width <= 0 or height <= 0 or radius <= 0 or safety_margin < 0:
        raise ValueError(
            "Map dimensions and robot radius must be positive, and safety margin nonnegative."
        )

    margin = radius + safety_margin
    upper = np.array([width, height]) - margin
    if np.any(upper < margin):
        raise ValueError("The map is too small for the robot and safety margin.")

    left, bottom = (margin - waypoints).T
    right, top = (waypoints - upper).T
    return np.column_stack((left, right, bottom, top))


def validate_fixed_endpoints(scenario):
    """Reject boundary violations beyond the shared absolute feasibility tolerance."""
    violations = boundary_violations(scenario, _endpoints(scenario))
    for name, residuals in zip(("start", "goal"), violations):
        if np.any(residuals > DEFAULT_FEASIBILITY_TOLERANCE):
            raise ValueError(f"Scenario {name} lies outside the usable map bounds.")
