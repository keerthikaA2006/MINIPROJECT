"""Shared strict numerical validators; never modify caller-owned arrays."""
from numbers import Integral
import numpy as np


def finite_array(value, ndim, name="array", nonempty=True):
    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be numeric") from exc
    if array.ndim != ndim or (nonempty and (not array.size or 0 in array.shape)) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite non-empty {ndim}-dimensional array")
    return array


def integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def scalar(value, name, minimum=None, maximum=None, strict_min=False):
    if isinstance(value, (bool, np.bool_)) or np.ndim(value) != 0:
        raise ValueError(f"Invalid {name}")
    try:
        value = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid {name}") from exc
    if not np.isfinite(value) or (minimum is not None and (value <= minimum if strict_min else value < minimum)) or (maximum is not None and value > maximum):
        raise ValueError(f"Invalid {name}")
    return value
