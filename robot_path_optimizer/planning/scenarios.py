"""Static and moving-obstacle benchmark scenarios."""

import numpy as np


WALL_COURSE_TICK = 3.5


def _static_obstacle_position(_time):
    return np.array([5.0, 5.0])


def static_scenario():
    """Return a fresh scenario dictionary in the shared format."""
    return {
        "name": "Single static obstacle",
        "width": 10.0,
        "height": 10.0,
        "start": np.array([1.0, 5.0]),
        "goal": np.array([9.0, 5.0]),
        "robot_radius": 0.2,
        "safety_margin": 0.1,
        "obstacles": [
            {
                "name": "Central obstacle",
                "radius": 1.0,
                "position_at": _static_obstacle_position,
            }
        ],
    }


def _vertical_obstacle(name, radius, x, y, speed=0.0):
    def position_at(time):
        return np.array([x, y + speed * time])

    return {"name": name, "radius": radius, "position_at": position_at}


def detour_demo_scenario():
    """Create a crossing that blocks straight travel at the default speed and deadline."""
    scenario = static_scenario()
    scenario.update(
        name="forced_detour",
        obstacles=[_vertical_obstacle("Slow crossing", 0.95, 5.0, 4.1, 0.25)],
    )
    return scenario


def multi_obstacle_scenario(crossings="staggered"):
    """Build a matched three-obstacle case for the 10-second benchmark.

    The staggered movers cross y=5 at 3 s and 7 s. The early case
    advances both trajectories by 2 s. The parked case freezes them
    at the staggered case's initial positions.
    """
    if crossings not in ("parked", "early", "staggered"):
        raise ValueError("Crossings must be 'parked', 'early', or 'staggered'.")

    scenario = static_scenario()
    advance = 2.0 if crossings == "early" else 0.0
    moving = crossings != "parked"
    west_speed = 0.48
    east_speed = -0.5
    scenario.update(
        name=f"multi_obstacle_{crossings}",
        obstacles=[
            _vertical_obstacle("Fixed island", 0.9, 5.0, 6.3),
            _vertical_obstacle(
                "West crossing", 0.65, 3.2, 5.0 + west_speed * (advance - 3.0),
                west_speed if moving else 0.0,
            ),
            _vertical_obstacle(
                "East crossing", 0.75, 7.0, 5.0 + east_speed * (advance - 7.0),
                east_speed if moving else 0.0,
            ),
        ],
    )
    return scenario


def slalom_scenario(crossings="staggered"):
    """Return a 16 × 10 course with two islands and two parked or moving obstacles."""
    if crossings not in ("fixed", "staggered", "delayed"):
        raise ValueError("Crossings must be 'fixed', 'staggered', or 'delayed'.")

    scenario = static_scenario()
    delay = 2.0 if crossings == "delayed" else 0.0
    speed = 0.2
    west_y = 5.65 - speed * (6.4 + delay)
    east_y = 4.4 + speed * (14.4 + delay)
    if crossings == "fixed":
        # Park the west disc at its 4 s position and the east disc at its 12 s
        # position. Each occupies the centerline throughout the run.
        west_y += speed * 4.0
        east_y -= speed * 12.0
        speed = 0.0
    scenario.update(
        name=f"slalom_{crossings}", width=16.0, goal=np.array([15.0, 5.0]),
        obstacles=[
            _vertical_obstacle("North island", 0.8, 7.5, 6.6),
            _vertical_obstacle("South island", 0.8, 9.0, 3.4),
            _vertical_obstacle("West crossing", 1.1, 5.5, west_y, speed),
            _vertical_obstacle("East crossing", 1.1, 11.0, east_y, -speed),
        ],
    )
    return scenario


def _middle_patrol_position(time):
    # Reversals and speed changes land on replanning ticks.
    ticks = (0, 2, 3, 5, 7, 9, 12)
    positions = (13.05, 9.85, 13.05, 10.15, 9.85, 13.05, 9.85)
    return np.array([np.interp(time / WALL_COURSE_TICK, ticks, positions), 8.15])


def static_wall_pattern(pattern):
    """Build a solid-wall layout for untimed path optimization."""
    layouts = {
        "long_bow": {
            "width": 150.0, "height": 45.0, "start": (1.0, 21.5), "goal": (149.0, 21.5),
            "walls": [[(5.0, 0.0), (145.0, 4.0)], [(5.0, 39.0), (145.0, 45.0)]],
        },
        "tight_hairpin": {
            "width": 16.0, "height": 14.0, "start": (1.0, 10.0), "goal": (15.0, 10.0),
            "walls": [[(6.8, 3.6), (9.2, 14.0)], [(6.3, 0.0), (9.7, 2.5)]],
        },
        "dense_switchbacks": {
            "width": 24.0, "height": 14.0, "start": (1.0, 7.0), "goal": (23.0, 7.0),
            "walls": [
                [(5.0, 5.1), (6.25, 14.0)], [(11.0, 0.0), (12.4, 8.65)],
                [(17.0, 5.4), (18.4, 14.0)],
            ],
        },
    }
    layout = layouts.get(pattern)
    if layout is None:
        raise ValueError(f"Unknown static wall pattern: {pattern!r}.")

    scenario = static_scenario()
    scenario.update(name=pattern, obstacles=[])
    scenario.update(layout, start=np.array(layout["start"]), goal=np.array(layout["goal"]))
    return scenario


def wall_course_scenario(crossings="staggered"):
    """Build a station-to-goal mission through three barriers and optional traffic."""
    if crossings not in ("walls_only", "staggered", "delayed"):
        raise ValueError("Crossings must be 'walls_only', 'staggered', or 'delayed'.")

    scenario = static_scenario()
    obstacles = []
    if crossings != "walls_only":
        delay = WALL_COURSE_TICK if crossings == "delayed" else 0.0
        obstacles = [
            {
                "name": "Middle patrol",
                "radius": 0.72,
                "position_at": lambda time: _middle_patrol_position(time - delay),
            },
            _vertical_obstacle("East mover", 0.95, 16.7, 8.8 + 0.11 * delay, -0.11),
        ]
    outer_bottom, middle_top = 4.8, 7.2
    low_seed, high_seed = outer_bottom - 1.25, middle_top + 1.25
    scenario.update(
        name=f"wall_course_{crossings}", width=20.0, height=13.0,
        start=np.array([1.0, 6.0]), goal=np.array([19.0, 6.0]),
        station=np.array([8.0, 9.65]),
        walls=[
            [(4.9, outer_bottom), (6.05, 13.0)],
            [(9.4, 0.0), (10.6, middle_top)],
            [(13.95, outer_bottom), (15.1, 13.0)],
        ],
        seed_to_station=[(5.1, low_seed), (6.45, low_seed)],
        seed_via=[(10.4, high_seed), (14.15, low_seed), (14.9, low_seed)],
        obstacles=obstacles,
    )
    return scenario


def resample_polyline(vertices, count):
    """Return points at equal distances along a polyline."""
    vertices = np.asarray(vertices, dtype=float)
    lengths = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
    arc_lengths = np.concatenate(([0.0], np.cumsum(lengths)))
    samples = np.linspace(0.0, arc_lengths[-1], count)
    return np.column_stack(
        [np.interp(samples, arc_lengths, coordinate) for coordinate in vertices.T]
    )


def initial_path(scenario):
    """Return 22 points equally spaced by arc length along the seed polyline."""
    return resample_polyline([scenario["start"], [5.0, 7.0], scenario["goal"]], 22)


def straight_line_path(scenario):
    """Return the 22-point straight path used as a collision test case."""
    return np.linspace(scenario["start"], scenario["goal"], 22)
