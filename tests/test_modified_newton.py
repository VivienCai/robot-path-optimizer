import unittest

import numpy as np

from robot_path_optimizer.optimizers.modified_newton import _descent_direction, optimize


class ModifiedNewtonTests(unittest.TestCase):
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

    def test_indefinite_hessian_floors_only_weak_curvature(self):
        basis = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0)
        hessian = basis @ np.diag([-2.0, 3.0]) @ basis.T
        gradient = np.array([1.0, 2.0])

        direction, slope = _descent_direction(hessian, gradient, floor=0.5)

        adjusted_hessian = basis @ np.diag([0.5, 3.0]) @ basis.T
        np.testing.assert_allclose(adjusted_hessian @ direction, -gradient)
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
