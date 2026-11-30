import unittest
from unittest.mock import patch

import numpy as np

from robot_path_optimizer.optimizers.modified_newton import _descent_direction, optimize


class ModifiedNewtonTests(unittest.TestCase):
    def test_weak_direction_is_retried_with_a_higher_floor(self):
        x0 = np.array([1.0, 0.0])
        with patch(
            "robot_path_optimizer.optimizers.modified_newton._descent_direction",
            side_effect=[(np.array([-0.01, 1.0]), -0.02), (np.array([-1.0, 0.0]), -2.0)],
        ) as direction:
            result = optimize(lambda x: x @ x, x0, {"max_iterations": 1})

        self.assertEqual([call.args[2] for call in direction.call_args_list], [0.001, 0.01])
        self.assertEqual(result["objective_history"], [1.0, 0.0])
        self.assertEqual(result["function_evaluations"], 14)

    def test_exhausted_newton_backtracking_retries_with_a_higher_floor(self):
        with patch(
            "robot_path_optimizer.optimizers.modified_newton._descent_direction",
            side_effect=[(np.array([-2048.0]), -4096.0), (np.array([-1.0]), -2.0)],
        ) as direction:
            result = optimize(lambda x: x @ x, np.array([1.0]), {"max_iterations": 1})

        self.assertEqual([call.args[2] for call in direction.call_args_list], [0.001, 0.01])
        self.assertEqual(result["objective_history"], [1.0, 0.0])
        # Initial value, four derivative probes, eight rejected trials, one accepted trial.
        self.assertEqual(result["function_evaluations"], 14)

    def test_exhausted_newton_retries_fall_back_to_negative_gradient(self):
        probes = []

        def objective(x):
            probes.append(float(x[0]))
            return x @ x

        with patch(
            "robot_path_optimizer.optimizers.modified_newton._descent_direction",
            return_value=(np.array([-2048.0]), -4096.0),
        ) as direction:
            result = optimize(
                objective, np.array([1.0]), {"fd_step": 0.125, "max_iterations": 1}
            )

        self.assertEqual([call.args[2] for call in direction.call_args_list], [0.001, 0.01, 0.1])
        self.assertEqual(probes[-2:], [-1.0, 0.0])
        self.assertEqual(result["objective_history"], [1.0, 0.0])
        # Five initial/derivative calls, 24 rejected Newton trials, two gradient trials.
        self.assertEqual(len(probes), 31)
        self.assertEqual(result["function_evaluations"], len(probes))

    def test_mixed_curvature_reaches_quadratic_minimum_in_one_step(self):
        hessian = np.array([[4.0, 1.0], [1.0, 2.0]])
        minimum = np.array([1.0, -2.0])
        calls = 0

        def objective(x):
            nonlocal calls
            calls += 1
            offset = x - minimum
            return 0.5 * offset @ hessian @ offset

        result = optimize(
            objective,
            np.array([3.0, 4.0]),
            {"fd_step": 0.125, "hessian_step": 0.125, "max_iterations": 1},
        )

        self.assertEqual(result["iterations"], 1)
        np.testing.assert_allclose(result["x"], minimum, rtol=0.0, atol=1e-12)
        # One initial value, four gradient probes, eight Hessian probes, one trial.
        self.assertEqual(calls, 14)
        self.assertEqual(result["function_evaluations"], calls)

    def test_indefinite_hessian_is_shifted_to_produce_descent(self):
        hessian = np.diag([-2.0, 3.0])
        gradient = np.array([1.0, 2.0])

        direction, slope = _descent_direction(hessian, gradient, floor=0.5)

        # A shift of 2.5 raises the smallest eigenvalue to 0.5.
        shifted_hessian = np.diag([0.5, 5.5])
        np.testing.assert_allclose(shifted_hessian @ direction, -gradient)
        self.assertAlmostEqual(slope, float(gradient @ direction))
        self.assertLess(slope, 0.0)

    def test_invalid_hessian_probes_fall_back_to_steepest_descent(self):
        def objective(x):
            if abs(x[0] - 3.0) == 0.125:
                return np.inf
            return x[0] ** 2

        result = optimize(
            objective,
            np.array([3.0]),
            {"fd_step": 0.5, "hessian_step": 0.125, "max_iterations": 1},
        )

        np.testing.assert_array_equal(result["x"], [0.0])
        self.assertEqual(result["iterations"], 1)
        self.assertEqual(result["objective_history"], [9.0, 0.0])


if __name__ == "__main__":
    unittest.main()
