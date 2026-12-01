import unittest

import numpy as np

from robot_path_optimizer.optimizers.steepest_descent import optimize
from robot_path_optimizer.planning.geometry import validate_path
from robot_path_optimizer.planning.objective import pack_path
from robot_path_optimizer.planning.penalty import optimize_static, run_penalty_schedule
from robot_path_optimizer.planning.scenarios import initial_path, static_scenario


class PenaltyScheduleTests(unittest.TestCase):
    def test_fixed_weights_warm_starts_and_totals(self):
        x0 = np.array([2.0])
        calls = []

        def solve(objective, x, settings):
            calls.append((objective(x), settings["max_iterations"]))
            x -= 1
            settings.clear()
            return {
                "x": x, "objective_history": [objective(x)], "iterations": 1,
                "function_evaluations": 2, "runtime": 0.25, "termination_reason": "test",
            }

        result = run_penalty_schedule(
            lambda rho: lambda x: rho + x[0], solve, x0, {"max_iterations": 1}, [1, 10]
        )
        self.assertEqual(calls, [(3, 1), (11, 1)])
        self.assertEqual([stage["objective_history"] for stage in result["stages"]], [[2], [10]])
        np.testing.assert_array_equal(x0, [2])
        np.testing.assert_array_equal(result["x"], [0])
        self.assertEqual(result["function_evaluations"], 4)
        self.assertEqual(result["iterations"], 2)
        self.assertEqual(result["runtime"], 0.5)
        self.assertTrue(result["schedule_completed"])

    def test_rejects_invalid_weights_before_solving(self):
        for weights in ([], [1, 1], [2, 1], [-1], [np.nan], [np.inf], ["2"]):
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                run_penalty_schedule(None, None, [0], {}, weights)

    def test_invalid_stage_stops_schedule(self):
        result = run_penalty_schedule(
            lambda rho: lambda x: np.nan, optimize, [1], {}, [1, 2]
        )
        self.assertFalse(result["schedule_completed"])
        self.assertEqual(len(result["stages"]), 1)
        self.assertEqual(result["function_evaluations"], 1)
        np.testing.assert_array_equal(result["x"], [1])

    def test_static_wrapper_validates_final_path(self):
        scenario = static_scenario()
        x0 = pack_path(initial_path(scenario))
        result = optimize_static(scenario, optimize, x0, {"max_iterations": 2}, [10, 100])
        self.assertEqual([stage["rho"] for stage in result["stages"]], [10, 100])
        self.assertEqual(result["validation"], validate_path(scenario, result["path"]))
        self.assertGreater(result["iterations"], 0)

    def test_static_planning_buffer_does_not_tighten_validation(self):
        scenario = static_scenario()
        scenario.update(obstacles=[], walls=[[(4, 0), (6, 4.68)]])
        result = optimize_static(
            scenario, optimize, [], {"max_iterations": 0}, [100], planning_buffer=0.05,
        )
        self.assertAlmostEqual(result["stages"][0]["objective_history"][0], 8 + 100 * 0.03**2)
        self.assertTrue(result["validation"]["feasible"])
        self.assertAlmostEqual(result["validation"]["minimum_clearance"], 0.12)
