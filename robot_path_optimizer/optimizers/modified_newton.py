"""Finite-difference modified Newton with Armijo backtracking."""

import time

import numpy as np

from .steepest_descent import _central_gradient, _integer_setting, _real_scalar


def _positive_setting(settings, name, default):
    value = _real_scalar(settings.get(name, default))
    if not 0.0 < value < np.inf:
        raise ValueError(f"{name} must be finite and positive.")
    return value


def _central_hessian(evaluate, x, value, step):
    """Estimate diagonal and mixed second derivatives using central differences."""
    size = x.size
    hessian = np.empty((size, size))
    with np.errstate(over="ignore", invalid="ignore", under="ignore", divide="ignore"):
        upper = x + step
        lower = x - step
        step_squared = step * step
        if not (0.0 < step_squared < np.inf and np.isfinite(upper).all()
                and np.isfinite(lower).all() and np.all(lower < x) and np.all(x < upper)):
            return None

        for i in range(size):
            forward = x.copy()
            backward = x.copy()
            forward[i], backward[i] = upper[i], lower[i]
            f_plus, f_minus = evaluate(forward), evaluate(backward)
            hessian[i, i] = ((f_plus - value) + (f_minus - value)) / step_squared

            for j in range(i):
                forward[j] = backward[j] = upper[j]
                upper_difference = evaluate(forward) - evaluate(backward)
                forward[j] = backward[j] = lower[j]
                lower_difference = evaluate(forward) - evaluate(backward)
                forward[j] = backward[j] = x[j]
                mixed = ((upper_difference - lower_difference) / step_squared) / 4.0
                hessian[i, j] = hessian[j, i] = mixed

    if not np.isfinite(hessian).all():
        return None
    return hessian


def _descent_direction(hessian, gradient, floor):
    """Use shifted Newton curvature when it yields a finite descent direction."""
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        if hessian is not None:
            try:
                smallest = np.linalg.eigvalsh(hessian)[0]
                shift = max(0.0, floor - smallest)
                adjusted = hessian + shift * np.eye(gradient.size)
                direction = np.linalg.solve(adjusted, -gradient)
                slope = float(gradient @ direction)
                if np.isfinite(direction).all() and np.isfinite(slope) and slope < 0.0:
                    return direction, slope
            except np.linalg.LinAlgError:
                pass
        return -gradient, -float(gradient @ gradient)


def optimize(objective, x0, settings):
    """Minimize a scalar objective from a private copy of the flat vector x0.

    Settings (with defaults):
        fd_step (1e-6): positive absolute central-difference perturbation.
        grad_tol (1e-6): nonnegative Euclidean gradient norm tolerance.
        max_iterations (1000): maximum number of accepted updates.
        initial_step (1.0): positive starting step for each line search.
        backtrack_factor (0.5): shrink factor strictly between zero and one.
        armijo_c (1e-4): sufficient-decrease constant between zero and one.
        max_line_search_steps (30): positive trial budget per line search.
        hessian_step (1e-4): positive absolute Hessian perturbation.
        hessian_floor (1e-3): positive minimum eigenvalue after shifting.

    Invalid inputs or settings raise ValueError. Numerical failures during
    optimization are reported in the result, with only valid values in the
    history (empty if the initial objective was invalid). The objective is
    expected to treat its input as read-only and to have any penalty weight
    bound by the caller for the duration of the solve.
    """
    start = time.perf_counter()
    initial = np.asarray(x0)
    if initial.ndim != 1 or initial.dtype.kind not in "iuf":
        raise ValueError("x0 must be a flat vector of real numbers.")
    with np.errstate(over="ignore", under="ignore"):
        x = initial.astype(float, copy=True)
    if not np.isfinite(x).all():
        raise ValueError("x0 must contain only finite values.")

    fd_step = _positive_setting(settings, "fd_step", 1e-6)
    hessian_step = _positive_setting(settings, "hessian_step", 1e-4)
    hessian_floor = _positive_setting(settings, "hessian_floor", 1e-3)
    initial_step = _positive_setting(settings, "initial_step", 1.0)
    grad_tol = _real_scalar(settings.get("grad_tol", 1e-6))
    backtrack_factor = _real_scalar(settings.get("backtrack_factor", 0.5))
    armijo_c = _real_scalar(settings.get("armijo_c", 1e-4))
    max_iterations = _integer_setting(settings, "max_iterations", 1000, 0)
    max_trials = _integer_setting(settings, "max_line_search_steps", 30, 1)
    if not 0.0 <= grad_tol < np.inf:
        raise ValueError("grad_tol must be finite and nonnegative.")
    if not 0.0 < backtrack_factor < 1.0:
        raise ValueError("backtrack_factor must be between zero and one.")
    if not 0.0 < armijo_c < 1.0:
        raise ValueError("armijo_c must be between zero and one.")

    function_evaluations = 0
    history = []
    iterations = 0

    def evaluate(point):
        nonlocal function_evaluations
        function_evaluations += 1
        try:
            return _real_scalar(objective(point))
        except (FloatingPointError, OverflowError):
            return float("nan")

    def result(reason):
        return {
            "x": x,
            "objective_history": history,
            "iterations": iterations,
            "runtime": time.perf_counter() - start,
            "function_evaluations": function_evaluations,
            "termination_reason": reason,
        }

    value = evaluate(x)
    if not np.isfinite(value):
        return result("Invalid initial objective: expected a finite real scalar.")
    history.append(value)

    while iterations < max_iterations:
        gradient = _central_gradient(evaluate, x, fd_step)
        if gradient is None:
            return result("Invalid numerical values in the central-difference gradient.")
        with np.errstate(over="ignore", under="ignore"):
            gradient_norm = float(np.hypot.reduce(gradient))
        if not np.isfinite(gradient_norm):
            return result("Invalid numerical value for the gradient norm.")
        if gradient_norm <= grad_tol:
            return result("Gradient norm is at or below tolerance.")

        hessian = _central_hessian(evaluate, x, value, hessian_step)
        accepted = None
        for multiplier in (1.0, 10.0, 100.0, None):
            if multiplier is None:
                direction = -gradient
                slope = -float(gradient @ gradient)
                trial_budget = max_trials
            else:
                direction, slope = _descent_direction(hessian, gradient, hessian_floor * multiplier)
                scale = gradient_norm * np.linalg.norm(direction)
                if not np.isfinite(scale) or -slope < 0.05 * scale:
                    continue
                trial_budget = min(max_trials, 8)
            if not np.isfinite(slope) or slope >= 0:
                continue
            step = initial_step
            for _ in range(trial_budget):
                with np.errstate(over="ignore", under="ignore"):
                    trial = x + step * direction
                if np.array_equal(trial, x):
                    break
                if np.isfinite(trial).all():
                    trial_value = evaluate(trial)
                    bound = value + armijo_c * step * slope
                    if np.isfinite(trial_value) and trial_value < value and trial_value <= bound:
                        accepted = trial, trial_value
                        break
                step *= backtrack_factor
            if accepted is not None:
                break
        if accepted is None:
            return result("Line search failed: no trial satisfied Armijo within the trial limit.")
        x, value = accepted
        history.append(value)
        iterations += 1

    return result("Iteration limit reached.")
