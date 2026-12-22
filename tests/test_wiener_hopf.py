import numpy as np
import pytest
from src.wiener_hopf import *


def test_exact_toeplitz_regularizer_and_solution():
    x = np.array([1., 2., -1., 3., 4.])
    before = x.copy()
    ac = autocorrelation_biased(x, 2)
    R, r = build_wiener_hopf_system(x, 2, .001)
    np.testing.assert_allclose(R, [[ac[0]+.001, ac[1]], [ac[1], ac[0]+.001]])
    np.testing.assert_allclose(R @ solve_wiener_hopf(R, r), r)
    np.testing.assert_array_equal(x, before)


@pytest.mark.parametrize("lag", [-1, 1.5, True, 3])
def test_invalid_lag(lag):
    with pytest.raises(ValueError):
        autocorrelation_biased([1.,2.,3.], lag)


@pytest.mark.parametrize("order,regularizer", [(0,1e-6),(1.5,1e-6),(True,1e-6),(12,0),(12,-1),(12,np.nan)])
def test_invalid_order_regularization(order, regularizer):
    with pytest.raises(ValueError):
        build_wiener_hopf_system(np.ones(400), order, regularizer)


@pytest.mark.parametrize("matrix,rhs", [([[1,2]],[1]), ([[1,2],[3,4]],[1]), ([[np.nan]],[1]), ([[1]],[np.inf])])
def test_invalid_system(matrix,rhs):
    with pytest.raises(ValueError):
        solve_wiener_hopf(matrix,rhs)


def test_singular_error_recommends_regularization():
    with pytest.raises(ValueError, match="positive regularization"):
        solve_wiener_hopf(np.zeros((2,2)), np.ones(2))


def test_reverse_history_and_no_mutation():
    x, a = np.array([1.,2.,4.,8.]), np.array([.5,.25])
    np.testing.assert_allclose(compute_prediction_residual(x,a), [4-(.5*2+.25*1),8-(.5*4+.25*2)])
    np.testing.assert_array_equal(a,[.5,.25])


@pytest.mark.parametrize("x,a", [([1],[1]), ([1,2],[]), ([1,np.nan],[1]), ([[1,2]],[1]), ([1,2],[np.inf])])
def test_invalid_residual_inputs(x,a):
    with pytest.raises(ValueError):
        compute_prediction_residual(x,a)
