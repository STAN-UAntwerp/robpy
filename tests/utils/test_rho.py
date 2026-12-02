"""The hyperbolic tangent (wrapping) loss of cellPCA. Reference values from rho_tanh,
weight_tanh and calculateq1q2 of the R code of Centofanti, Hubert & Rousseeuw."""

import numpy as np

from robpy.utils.rho import TanhWrapping, calculate_q1q2

X = np.array([-6, -4, -3.5, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3.5, 4, 6.0])


def test_default_parametrization_matches_r():
    rho = [3.762213, 3.762213, 3.601043, 1.863315, 1.125, 0.5, 0.125, 0.0]
    weight = [0, 0, 0.1788512, 0.7229463, 1, 1, 1, 1]
    loss = TanhWrapping()
    np.testing.assert_allclose(loss.rho(X), rho + rho[-2::-1], atol=1e-6)
    np.testing.assert_allclose(loss.weight(X), weight + weight[-2::-1], atol=1e-6)
    np.testing.assert_allclose(loss.psi(X), loss.weight(X) * X)
    # b rescales the argument
    np.testing.assert_allclose(TanhWrapping(b=3.0).rho(2 * X), loss.rho(X))


def test_custom_parametrization_matches_r():
    loss = TanhWrapping(bb=0.7722239, cc=1.02778, q1=2.350072, q2=1.335335)
    rho = [0.3987097] * 5 + [0.3974991, 0.125, 0.0]
    weight = [0] * 5 + [0.08713738, 1, 1]
    np.testing.assert_allclose(loss.rho(X), rho + rho[-2::-1], atol=1e-6)
    np.testing.assert_allclose(loss.weight(X), weight + weight[-2::-1], atol=1e-6)
    # q1 and q2 are computed when they are not given
    np.testing.assert_allclose(calculate_q1q2(0.7722239, 1.02778), [2.350074, 1.335335], atol=1e-4)
    computed = TanhWrapping(bb=0.7722239, cc=1.02778)
    np.testing.assert_allclose(computed.rho(X), loss.rho(X), atol=1e-4)


def test_quadratic_case_and_missing_values():
    quadratic = TanhWrapping(bb=200.0, cc=300.0)
    np.testing.assert_allclose(quadratic.rho(X), X**2)
    np.testing.assert_allclose(quadratic.weight(X), np.ones_like(X))
    values = np.array([1.0, np.nan, -2.0])
    for loss in (TanhWrapping(), quadratic):
        assert np.isnan(loss.rho(values)[1]) and np.isnan(loss.weight(values)[1])
        assert not np.isnan(loss.rho(values)[[0, 2]]).any()
