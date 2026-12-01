import json
import unittest

import numpy as np

from robot_path_optimizer.experiments.static import (
    SHARED_SETTINGS, compare_static, compare_wall_stress, static_cases,
    wall_stress_cases,
)
from robot_path_optimizer.optimizers.steepest_descent import optimize
from robot_path_optimizer.planning.geometry import point_to_segment_distance, validate_path
from robot_path_optimizer.planning.objective import path_length
from robot_path_optimizer.planning.scenarios import static_scenario


class StaticComparisonTests(unittest.TestCase):
    def test_stress_cases_use_clear_static_seeds_and_paired_iteration_caps(self):
        seeds = {name: (scenario, seed) for name, scenario, seed, _ in wall_stress_cases()}
        self.assertEqual(
            {name: len(seed) - 2 for name, (_, seed) in seeds.items()},
            {"long_bow": 10, "tight_hairpin": 10, "dense_switchbacks": 24},
        )
        for scenario, seed in seeds.values():
            self.assertEqual(scenario["obstacles"], [])
            self.assertTrue(validate_path(scenario, seed)["feasible"])

        rows = list(compare_wall_stress({"steepest_descent": None, "modified_newton": None}))
        for steepest, newton in zip(rows[::2], rows[1::2]):
            for key in ("case", "weights", "planning_buffer", "initial_path"):
                self.assertEqual(steepest[key], newton[key])
            self.assertGreater(steepest["settings"]["max_iterations"], newton["settings"]["max_iterations"])

    def test_matched_run_records_metrics_and_unavailable_method(self):
        settings = {**SHARED_SETTINGS, "max_iterations": 2}
        rows = list(compare_static(
            static_cases(), {"steepest": optimize, "pending": None}, settings
        ))
        actual, unavailable = rows
        self.assertEqual(actual["status"], "evaluated")
        self.assertEqual(unavailable["status"], "unavailable")
        for key in ("initial_path", "settings", "weights"):
            self.assertEqual(actual[key], unavailable[key])
        self.assertEqual(len(actual["stages"]), 3)
        self.assertGreater(actual["function_evaluations"], 0)
        self.assertIsInstance(actual["goal_reached_without_collision"], bool)
        json.dumps(rows, allow_nan=False)

    def test_errors_are_retained_and_other_methods_run(self):
        def fail(*_):
            raise ValueError("invalid method settings")

        rows = list(compare_static(static_cases(), {"failing": fail, "other": None}, {}))
        self.assertEqual([row["status"] for row in rows], ["error", "unavailable"])
        self.assertEqual(rows[0]["termination_reason"], "invalid method settings")

    def test_feasible_fallback_preserves_infeasible_final_result(self):
        scenario = static_scenario()
        seed = np.array([[1, 5], [5, 7], [9, 5]])
        stages = iter(([5, 6.5], [5, 5]))

        def solve(objective, x0, settings):
            x = np.array(next(stages))
            return {
                "x": x, "objective_history": [objective(x0), objective(x)],
                "iterations": 1, "function_evaluations": 2, "runtime": 0.0,
                "termination_reason": "test",
            }

        row, = compare_static([("test", scenario, seed, [10, 100])], {"test": solve}, {})
        self.assertFalse(row["goal_reached_without_collision"])
        self.assertEqual(row["path"][1], [5, 5])
        self.assertGreater(row["max_constraint_violation"], 0)
        self.assertEqual(row["feasible_fallback"]["source"], "stage")
        self.assertEqual(row["feasible_fallback"]["rho"], 10)
        self.assertEqual(row["feasible_fallback"]["path"][1], [5, 6.5])

    def test_one_factor_cases_include_waypoint_counts_and_variations(self):
        cases = {name: (scenario, seed, weights) for name, scenario, seed, weights in static_cases(True)}
        self.assertEqual(len(cases["waypoints_10"][1]), 12)
        self.assertEqual(len(cases["waypoints_40"][1]), 42)
        self.assertNotEqual(cases["higher_weights"][2], cases["baseline"][2])
        self.assertEqual(len(cases), 6)

    def test_waypoint_count_variants_preserve_the_baseline_polyline(self):
        paths = {name: seed for name, _, seed, _ in static_cases(True)}
        baseline = paths["baseline"]
        for label in ("waypoints_10", "waypoints_40"):
            with self.subTest(label=label):
                variant = paths[label]
                self.assertAlmostEqual(path_length(variant), path_length(baseline))
                for points, reference in ((baseline, variant), (variant, baseline)):
                    for point in points:
                        distance = min(
                            point_to_segment_distance(point, start, end)
                            for start, end in zip(reference[:-1], reference[1:])
                        )
                        self.assertLess(distance, 1e-12)
