"""Segment geometry and independent validation for static paths."""

import numpy as np


DEFAULT_FEASIBILITY_TOLERANCE = 1e-9


def point_to_segment_distance(point, start, end):
    """Return the Euclidean distance from a point to a closed segment."""
    point = np.asarray(point, dtype=float)
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    direction = end - start
    length_squared = np.dot(direction, direction)
    if length_squared == 0.0:
        return float(np.linalg.norm(point - start))

    fraction = np.clip(np.dot(point - start, direction) / length_squared, 0.0, 1.0)
    closest = start + fraction * direction
    return float(np.linalg.norm(point - closest))


def wall_bounds(scenario):
    """Read optional walls as pairs of lower and upper rectangle corners."""
    walls = np.asarray(scenario.get("walls", ()), dtype=float)
    if walls.shape == (0,):
        return walls.reshape(0, 2, 2)
    if walls.ndim != 3 or walls.shape[1:] != (2, 2) or not np.isfinite(walls).all():
        raise ValueError("Walls must contain pairs of finite 2D corners.")
    if np.any(walls[:, 1] <= walls[:, 0]):
        raise ValueError("Each wall must have positive width and height.")
    return walls


def _point_segment_distances(point, start, end):
    direction = end - start
    offset = point - start
    length_squared = np.sum(direction * direction, axis=-1)
    projection = np.sum(offset * direction, axis=-1)
    fraction = np.divide(
        projection, length_squared, out=np.zeros_like(projection), where=length_squared > 0,
    )
    difference = offset - np.clip(fraction, 0, 1)[..., None] * direction
    return np.hypot(difference[..., 0], difference[..., 1])


def path_wall_distances(path, walls):
    """Return distances from path segments to solid axis-aligned walls."""
    a, b = path[:-1, None], path[1:, None]
    lower, upper = walls[None, :, 0], walls[None, :, 1]
    direction = b - a
    parallel = direction == 0
    divisor = np.where(parallel, 1.0, direction)
    first = (lower - a) / divisor
    last = (upper - a) / divisor
    enter = np.where(parallel, -np.inf, np.minimum(first, last)).max(axis=-1)
    leave = np.where(parallel, np.inf, np.maximum(first, last)).min(axis=-1)
    # Both axes must allow the same segment parameter within [0, 1].
    intersects = (
        np.all(~parallel | ((lower <= a) & (a <= upper)), axis=-1)
        & (np.maximum(enter, 0.0) <= np.minimum(leave, 1.0))
    )

    # For disjoint segments the closest pair includes a path endpoint or a wall corner.
    gap_a = np.maximum(np.maximum(lower - a, a - upper), 0.0)
    gap_b = np.maximum(np.maximum(lower - b, b - upper), 0.0)
    endpoint_gaps = np.minimum(
        np.hypot(gap_a[..., 0], gap_a[..., 1]),
        np.hypot(gap_b[..., 0], gap_b[..., 1]),
    )
    corners = np.stack((
        lower, upper,
        np.stack((lower[..., 0], upper[..., 1]), axis=-1),
        np.stack((upper[..., 0], lower[..., 1]), axis=-1),
    ), axis=2)
    corner_gaps = _point_segment_distances(corners, a[:, :, None], b[:, :, None]).min(axis=-1)
    return np.where(intersects, 0.0, np.minimum(endpoint_gaps, corner_gaps))


def validate_path(scenario, path, *, tolerance=DEFAULT_FEASIBILITY_TOLERANCE):
    """Report static feasibility, constraint violations, and endpoint error.

    Clearance is measured from the robot's outer edge to the nearest circle
    or wall. An empty map has infinite clearance.
    """
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 2:
        raise ValueError("Path must have shape (n, 2) with at least two points.")
    if not np.isfinite(path).all():
        raise ValueError("Path coordinates must be finite.")
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Feasibility tolerance must be finite and nonnegative.")

    endpoints = np.asarray([scenario["start"], scenario["goal"]], dtype=float)
    if endpoints.shape != (2, 2) or not np.isfinite(endpoints).all():
        raise ValueError("Scenario start and goal must be finite 2D points.")
    endpoint_error = float(np.max(np.abs(path[[0, -1]] - endpoints)))

    robot_radius = scenario["robot_radius"]
    safety_margin = scenario["safety_margin"]
    minimum_clearance = float("inf")
    for obstacle in scenario["obstacles"]:
        centre = np.asarray(obstacle["position_at"](0.0), dtype=float)
        if centre.shape != (2,) or not np.isfinite(centre).all():
            raise ValueError("Obstacle position must be a finite 2D point.")
        radius = obstacle["radius"]
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("Obstacle radius must be finite and positive.")

        for start, end in zip(path[:-1], path[1:]):
            clearance = point_to_segment_distance(centre, start, end) - radius - robot_radius
            if not np.isfinite(clearance):
                raise ValueError("Obstacle clearance must be finite.")
            minimum_clearance = min(minimum_clearance, clearance)
    walls = wall_bounds(scenario)
    if len(walls):
        distances = path_wall_distances(path, walls)
        if not np.isfinite(distances).all():
            raise ValueError("Wall clearance must be finite.")
        minimum_clearance = min(minimum_clearance, float(distances.min()) - robot_radius)
    obstacle_violation = max(0.0, safety_margin - minimum_clearance)

    # The inset rectangle is convex, so checking all vertices covers every segment.
    margin = robot_radius + safety_margin
    upper_bound = np.array([scenario["width"], scenario["height"]]) - margin
    boundary_violation = max(
        0.0, float(np.max(margin - path)), float(np.max(path - upper_bound))
    )
    return {
        "feasible": max(obstacle_violation, boundary_violation, endpoint_error) <= tolerance,
        "minimum_clearance": minimum_clearance,
        "max_obstacle_violation": obstacle_violation,
        "max_boundary_violation": boundary_violation,
        "max_endpoint_error": endpoint_error,
        "tolerance": tolerance,
    }
