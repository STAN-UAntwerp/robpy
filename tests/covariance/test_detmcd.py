import pytest
import numpy as np
from robpy.covariance.mcd import DetMCD


def test_fit_sets_object_attributes():
    # given
    X = np.random.rand(100, 2)
    # when
    estimator = DetMCD().fit(X)
    # then
    assert hasattr(estimator, "covariance_")


@pytest.mark.parametrize(
    "alpha, n, p,  expected_h_subset_size",
    [
        (None, 100, 2, 51),
        (70, 100, 3, 70),
        (0.75, 1000, 5, 750),
        (None, 1500, 4, 752),
    ],
)
def test_estimator_can_handle_different_settings(alpha, n, p, expected_h_subset_size):
    # given
    X = np.random.rand(n, p)
    # when
    estimator = DetMCD(alpha=alpha).fit(X)
    # then
    assert hasattr(estimator, "covariance_")
    assert len(estimator.best_subset.indices) == expected_h_subset_size


def test_finite_sample_correction():
    from robpy.covariance.utils.robustbase_mcd import mcd_small_sample

    # given
    X = np.random.default_rng(3).normal(size=(40, 3))
    # when
    raw = DetMCD(reweighting=False).fit(X)
    corrected = DetMCD(reweighting=False, finite_sample_correction=True).fit(X)
    # then: the raw covariance is multiplied by the factor of robustbase's .MCDcnp2
    h = corrected._get_h(X)
    np.testing.assert_allclose(
        corrected.covariance_, raw.covariance_ * mcd_small_sample(3, 40, h / 40), rtol=1e-12
    )
    assert DetMCD(finite_sample_correction=True).fit(X).covariance_.shape == (3, 3)
