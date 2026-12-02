"""Path utilities and the shared static path-planning objective."""

import numpy as np

from .geometry import (
    DEFAULT_FEASIBILITY_TOLERANCE, path_wall_distances, point_to_segment_distance, wall_bounds,
)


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


def _static_obstacles(scenario):
    robot_radius = float(scenario["robot_radius"])
    safety_margin = float(scenario["safety_margin"])
    if not (0 < robot_radius < np.inf and 0 <= safety_margin < np.inf):
        raise ValueError(
            "Robot radius must be finite and positive, and safety margin finite and nonnegative."
        )

    obstacles = []
    for obstacle in scenario["obstacles"]:
        centre = np.array(obstacle["position_at"](0.0), dtype=float)
        if centre.shape != (2,) or not np.isfinite(centre).all():
            raise ValueError("Obstacle position must be a finite 2D point.")
        radius = float(obstacle["radius"])
        required_distance = radius + robot_radius + safety_margin
        if radius <= 0 or not np.isfinite(required_distance):
            raise ValueError("Obstacle radius must be positive and the required distance finite.")
        obstacles.append((centre, required_distance))
    return obstacles


def _segment_residuals(path, obstacles):
    residuals = np.empty((len(obstacles), len(path) - 1))
    for row, (centre, required_distance) in enumerate(obstacles):
        for column, (start, end) in enumerate(zip(path[:-1], path[1:])):
            residuals[row, column] = required_distance - point_to_segment_distance(
                centre, start, end
            )
    if not np.isfinite(residuals).all():
        raise FloatingPointError("Obstacle residuals must be finite.")
    return residuals


def obstacle_violations(scenario, path):
    """Return signed residuals shaped (obstacles, segments) at time zero.

    Rows follow scenario order and columns follow path order. Positive
    values indicate a violation, including when both segment endpoints clear
    the obstacle but its interior does not.
    """
    return _segment_residuals(_points(path, "Path", 2), _static_obstacles(scenario))


def make_objective(scenario, rho):
    """Build objective(x) for a static scenario and a fixed penalty weight.

    The callable accepts flat intermediate waypoints and returns path length
    plus rho times the sum of squared positive circle, wall, and boundary residuals.
    Obstacle positions are captured at time zero. A zero weight evaluates
    geometric length alone.
    """
    weight = np.asarray(rho)
    if weight.ndim != 0 or weight.dtype.kind not in "iuf":
        raise ValueError("Penalty weight must be a finite nonnegative number.")
    rho = float(weight)
    if not 0 <= rho < np.inf:
        raise ValueError("Penalty weight must be a finite nonnegative number.")

    start, goal = _endpoints(scenario)
    scenario = {**scenario, "start": start, "goal": goal}
    validate_fixed_endpoints(scenario)
    obstacles = _static_obstacles(scenario)
    walls = wall_bounds(scenario).copy()
    wall_margin = float(scenario["robot_radius"]) + float(scenario["safety_margin"])
    for name, point in (("start", start), ("goal", goal)):
        for centre, required_distance in obstacles:
            distance = np.hypot(*(point - centre))
            if required_distance - distance > DEFAULT_FEASIBILITY_TOLERANCE:
                raise ValueError(f"Scenario {name} violates obstacle clearance.")
        if len(walls):
            distances = path_wall_distances(np.array([point, point]), walls)
            if np.any(wall_margin - distances > DEFAULT_FEASIBILITY_TOLERANCE):
                raise ValueError(f"Scenario {name} violates wall clearance.")

    def objective(x):
        path = reconstruct_path(scenario, x)
        length = path_length(path)
        if rho == 0:
            return length

        boundary = np.maximum(boundary_violations(scenario, path[1:-1]), 0.0)
        obstacle = np.maximum(_segment_residuals(path, obstacles), 0.0)
        penalty = np.square(boundary).sum() + np.square(obstacle).sum()
        if len(walls):
            wall = np.maximum(wall_margin - path_wall_distances(path, walls), 0.0)
            if not np.isfinite(wall).all():
                raise FloatingPointError("Wall residuals must be finite.")
            penalty += np.square(wall).sum()
        return float(length + rho * penalty)

    return objective
