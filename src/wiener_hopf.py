from __future__ import annotations
import numpy as np
from .validation import finite_array, integer, scalar


def autocorrelation_biased(frame, max_lag):
    x = finite_array(frame, 1, "Frame")
    max_lag = integer(max_lag, "Maximum lag", 0)
    if max_lag >= x.size:
        raise ValueError("Maximum lag must be shorter than the frame")
    ac = np.array([np.dot(x[:x.size-k], x[k:]) / x.size for k in range(max_lag + 1)])
    return finite_array(ac, 1, "Autocorrelation")


def build_wiener_hopf_system(frame, order=12, reg_lambda=1e-6):
    order = integer(order, "Predictor order")
    regularization = scalar(reg_lambda, "Regularization", 0, strict_min=True)
    ac = autocorrelation_biased(frame, order)
    indexes = np.abs(np.arange(order)[:, None] - np.arange(order)[None, :])
    return ac[indexes] + regularization * np.eye(order), ac[1:order + 1].copy()


def solve_wiener_hopf(R, r):
    matrix, rhs = finite_array(R, 2, "System matrix"), finite_array(r, 1, "Right-hand side")
    if matrix.shape != (rhs.size, rhs.size):
        raise ValueError("System matrix must be square and match the right-hand side")
    try:
        result = np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Singular Wiener-Hopf system; use positive regularization") from exc
    return finite_array(result, 1, "Coefficients")


def compute_prediction_residual(frame, coeffs):
    x, a = finite_array(frame, 1, "Frame"), finite_array(coeffs, 1, "Coefficients")
    if x.size <= a.size:
        raise ValueError("Frame must be longer than the coefficient vector")
    history = np.lib.stride_tricks.sliding_window_view(x, a.size + 1)[:, :-1]
    residual = x[a.size:] - history[:, ::-1] @ a
    return finite_array(residual, 1, "Residual")
