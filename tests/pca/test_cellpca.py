"""Tests of CellPCA beyond the comparison with the authors' R code (in
tests/regression/test_cell_mr.py): prediction on new rows, flags, scaling, displays and the
choice of k."""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from robpy.pca import CellPCA, select_k  # noqa: E402
from robpy.pca.cellpca import _kneedle  # noqa: E402

REFERENCE = Path(__file__).parents[1] / "reference"
sys.path.insert(0, str(REFERENCE))
from generate_inputs import low_rank  # noqa: E402


@pytest.fixture(scope="module")
def data():
    # 3 components, 4% cellwise outliers, 3% missing cells; rows 0-11 are off the subspace
    return low_rank(300, 8, 3, seed=6)


@pytest.fixture(scope="module")
def model(data):
    return CellPCA(3).fit(data)


def test_flags_of_the_training_data(model, data):
    np.testing.assert_array_equal(
        model.cellwise_outliers_, np.abs(model.standardized_residuals_) > np.sqrt(6.634897)
    )
    assert not model.cellwise_outliers_[np.isnan(data)].any()
    # the rows off the subspace get casewise weight 0, the others (nearly) never
    np.testing.assert_array_equal(model.row_outliers_, model.weights_rowwise_ == 0)
    assert model.row_outliers_[:12].sum() >= 10 and model.row_outliers_[12:].sum() <= 1
    low, high = model.row_cutoffs_
    assert 0 < low < high
    assert model.n_components_ == 3 and model.components_.shape == (8, 3)


def test_new_rows_in_the_subspace_are_fitted_exactly(model):
    # rows of the fitted subspace: their scores are recovered and no cell is flagged
    scores = model.scores_[20:60]
    X_new = model.location_ + scores @ model.components_.T
    np.testing.assert_allclose(model.predict_scores(X_new), scores, atol=1e-8)
    np.testing.assert_allclose(model.impute(X_new), X_new, atol=1e-8)
    assert not model.predict(X_new).any() and not model.predict_rows(X_new).any()


def test_predictions_of_new_rows():
    # fit on 1500 rows and predict 500 held-out rows: together, in two parts or one by one
    X = low_rank(2000, 10, 3, seed=21)
    model = CellPCA(3).fit(X[:1500])
    components = model.components_.copy()
    X_new = X[1500:]
    flags, rows, imputed = model.predict(X_new), model.predict_rows(X_new), model.impute(X_new)
    assert flags.shape == X_new.shape and rows.shape == (500,)
    assert not np.isnan(imputed).any()
    for part in (np.arange(0, 500, 2), np.arange(1, 500, 2), np.arange(7, 8)):
        np.testing.assert_array_equal(model.predict(X_new[part]), flags[part])
        np.testing.assert_array_equal(model.predict_rows(X_new[part]), rows[part])
        # the iterations stop when the change of all scores of the batch is small
        np.testing.assert_allclose(model.impute(X_new[part]), imputed[part], rtol=0.01)
    residuals = model.standardized_residuals(X_new)
    np.testing.assert_array_equal(np.isnan(residuals), np.isnan(X_new))
    np.testing.assert_array_equal(model.components_, components)


def test_scale_option_is_scale_equivariant(data):
    factors = np.arange(1.0, 9.0)
    scaled = CellPCA(3, scale=True).fit(data)
    rescaled = CellPCA(3, scale=True).fit(pd.DataFrame(data * factors))
    np.testing.assert_allclose(rescaled.components_, scaled.components_, atol=1e-10)
    np.testing.assert_allclose(rescaled.location_, scaled.location_ * factors, rtol=1e-10)
    np.testing.assert_allclose(rescaled.scale_, scaled.scale_ * factors, rtol=1e-10)
    np.testing.assert_allclose(rescaled.X_imputed_, scaled.X_imputed_ * factors, rtol=1e-10)
    np.testing.assert_array_equal(rescaled.cellwise_outliers_, scaled.cellwise_outliers_)
    X_new = low_rank(50, 8, 3, seed=7)
    np.testing.assert_allclose(
        rescaled.transform(pd.DataFrame(X_new * factors)), scaled.transform(X_new), atol=1e-8
    )
    np.testing.assert_allclose(
        rescaled.impute(X_new * factors), scaled.impute(X_new) * factors, rtol=1e-8
    )
    # given scales
    given = CellPCA(3, scale=scaled.scale_).fit(data)
    np.testing.assert_allclose(given.components_, scaled.components_, atol=1e-12)
    with pytest.raises(ValueError, match="positive column scales"):
        CellPCA(3, scale=np.ones(3)).fit(data)


def test_zero_scale_column_raises_a_clear_error(data):
    X = pd.DataFrame(data.copy(), columns=list("abcdefgh"))
    X.iloc[:200, 3] = 0.0
    with pytest.raises(ValueError, match=r"Columns \['d'\] have a robust scale"):
        CellPCA(3).fit(X)


def test_impute_keeps_dataframes(model, data):
    X_new = pd.DataFrame(data[:30], index=range(100, 130), columns=list("abcdefgh"))
    imputed = model.impute(X_new)
    assert isinstance(imputed, pd.DataFrame) and imputed.index.equals(X_new.index)
    with pytest.raises(ValueError, match="should have 8 columns"):
        model.predict(data[:5, :7])


def test_displays(model):
    distances = model.distances()
    assert all(v.shape == (300,) for v in distances.values())
    for draw in (
        model.cellmap,
        model.enhanced_outlier_map,
        model.total_deviation_plot,
        model.drop_plot,
        model.silhouette_plot,
        lambda: model.functional_cellmap(range(5)),
    ):
        assert draw() is not None
    plt.close("all")


def test_kneedle_matches_r():
    # values of kneedle in the reference code of select_k
    assert _kneedle(np.arange(6), np.array([10.415, 2.471, 0.529, 0.06, 0.021, 0.008])) == 1.0
    assert _kneedle(np.arange(7), np.array([10, 6, 3.5, 3.2, 3.0, 2.9, 2.85])) == 2.0


def test_select_k(data):
    result = select_k(data, k_values=range(1, 5), selection="fev", fev=0.99)
    objectives = result["objectives"]
    assert len(objectives) == 5 and np.all(np.diff(objectives) < 0)
    np.testing.assert_allclose(result["explained"], 1 - objectives[1:] / objectives[0])
    assert result["k"] == 1 + np.flatnonzero(result["explained"] > 0.99)[0]
    assert select_k(data, k_values=range(1, 5))["k"] in range(1, 5)
    with pytest.raises(ValueError, match="selection"):
        select_k(data, k_values=[1], selection="scree")


def test_cellpca_is_close_to_the_paper_code_on_octane():
    # octane spectra (p > n) with the results of the R code of the cellPCA paper. That code
    # computes the residual scales with an older M-scale than the cellMR code that CellPCA
    # follows (and reproduces exactly), so only the fit is compared, with tolerances.
    reference = np.load(Path(__file__).parent / "data" / "octane_cellpca_ref.npz")
    X = reference["X"]
    model = CellPCA(2).fit(X)
    sd = X.std()
    components = model.components_ * np.sign(np.sum(model.components_ * reference["V"], axis=0))
    assert np.median(np.abs(model.fitted_ - reference["Xfit"])) < 1e-3 * sd
    assert np.abs(model.location_ - reference["mu"]).max() < 1e-2 * sd
    assert np.abs(components - reference["V"]).max() < 5e-3
    assert abs(model.explained_variance_[0] - reference["eig"][0]) < 0.05 * reference["eig"][0]
