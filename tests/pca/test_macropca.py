"""Tests of MacroPCA. The reference results are from cellWise 2.5.7 (MacroPCA and
MacroPCApredict), see tests/reference/macropca_reference.R. MacroPCA is deterministic, so robpy
reproduces it up to rounding (the reference files have 10 significant digits)."""

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from robpy.pca import MacroPCA  # noqa: E402

REFERENCE = Path(__file__).parents[1] / "reference"
sys.path.insert(0, str(REFERENCE))
from generate_inputs import low_rank  # noqa: E402


def _reference(name: str) -> np.ndarray:
    return pd.read_csv(REFERENCE / "expected" / f"{name}.csv").to_numpy()


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-7)


CASES = {
    # case: (input, number of fitted rows, MacroPCA arguments)
    "macropca_k3": (REFERENCE / "data" / "macropca.csv", 200, dict(n_components=3)),
    "macropca_k2_noscale": (
        REFERENCE / "data" / "macropca.csv",
        200,
        dict(n_components=2, scale=False),
    ),
    "macropca_glass": (
        REFERENCE / "expected" / "macropca_glass_input.csv",
        None,
        dict(n_components=4),
    ),
}


@pytest.fixture(scope="module", params=list(CASES))
def fitted(request):
    path, n_fit, kwargs = CASES[request.param]
    X = pd.read_csv(path).to_numpy()
    return request.param, X, MacroPCA(**kwargs).fit(X[:n_fit])


def _check_rows(case, scores, od, sd, rows, residuals, flags, cells, full, signs):
    reference = _reference(f"{case}_rows")
    _close(od, reference[:, 0])
    _close(sd, reference[:, 1])
    np.testing.assert_array_equal(rows, (reference[:, 2] + reference[:, 3]) > 0)
    _close(scores * signs, _reference(f"{case}_scores"))
    np.testing.assert_allclose(residuals, _reference(f"{case}_residuals"), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(flags, _reference(f"{case}_flags") == 1)
    _close(cells, _reference(f"{case}_cells"))
    _close(full, _reference(f"{case}_full"))


def test_macropca_fit_matches_cellwise(fitted):
    case, _, model = fitted
    summary = _reference(f"{case}_summary")[0]
    assert model.n_components_ == summary[0] and model.h_ == summary[1]
    _close([model.od_cutoff_, model.sd_cutoff_], summary[2:])
    # loadings up to sign
    loadings = _reference(f"{case}_loadings")
    signs = np.sign(np.sum(model.components_ * loadings, axis=0))
    _close(model.components_ * signs, loadings)
    _close(model.explained_variance_, _reference(f"{case}_eigenvalues")[:, 0])
    columns = _reference(f"{case}_columns")
    _close(model.center_, columns[:, 0])
    _close(model.scale_, columns[:, 1])
    _close(model.residual_scale_, columns[:, 2])
    _check_rows(
        case,
        model.scores_,
        model.orthogonal_distances_,
        model.score_distances_,
        model.row_outliers_,
        model.standardized_residuals_,
        model.cellwise_outliers_,
        model.X_imputed_,
        model.X_full_imputed_,
        signs,
    )
    _close(model.X_na_imputed_, _reference(f"{case}_na"))


def test_macropca_predict_matches_cellwise_macropcapredict():
    X = pd.read_csv(REFERENCE / "data" / "macropca.csv").to_numpy()
    model = MacroPCA(n_components=3).fit(X[:200])
    X_new = X[200:]
    signs = np.sign(np.sum(model.components_ * _reference("macropca_k3_loadings"), axis=0))
    _check_rows(
        "macropca_k3_new",
        model.transform(X_new),
        *model.plot_outlier_map(X_new, return_distances=True)[1::-1],
        model.predict_rows(X_new),
        model.standardized_residuals(X_new),
        model.predict(X_new),
        model.impute(X_new),
        model.impute(X_new, kind="full"),
        signs,
    )
    _close(model.impute(X_new, kind="na"), _reference("macropca_k3_new_na"))
    plt.close("all")


def test_number_of_components():
    X = pd.read_csv(REFERENCE / "data" / "macropca.csv").to_numpy()[:200]
    # None: the smallest k with at least 80% explained variance, as cellWise suggests
    model = MacroPCA().fit(X)
    table = _reference("macropca_k0_table")
    _close(model.explained_variance_table_.to_numpy(), table)
    assert model.n_components_ == 2 == np.flatnonzero(table[:, 1] >= 0.8)[0] + 1
    assert MacroPCA(variance_explained=0.9).fit(X).n_components_ == 3
    # an integer is respected, up to kmax
    assert MacroPCA(n_components=4).fit(X).n_components_ == 4
    assert MacroPCA(n_components=4).fit(X).explained_variance_table_ is None
    with pytest.warns(UserWarning, match="larger than kmax"):
        assert MacroPCA(n_components=4, kmax=3).fit(X).n_components_ == 3


def test_predictions_of_new_rows_do_not_depend_on_the_other_new_rows():
    # fit on 1500 rows, predict 500 held-out rows: together, in two parts or one by one
    X = low_rank(2000, 10, 3, seed=21)
    model = MacroPCA(n_components=3).fit(X[:1500])
    components = model.components_.copy()
    X_new = X[1500:]
    flags, rows, imputed = model.predict(X_new), model.predict_rows(X_new), model.impute(X_new)
    for part in (np.arange(0, 500, 2), np.arange(1, 500, 2), np.arange(7, 8)):
        np.testing.assert_array_equal(model.predict(X_new[part]), flags[part])
        np.testing.assert_array_equal(model.predict_rows(X_new[part]), rows[part])
        # as in cellWise, the iterative imputation stops when the mean change of all imputed
        # cells of the batch is small, so the imputations depend slightly on the batch
        np.testing.assert_allclose(model.impute(X_new[part]), imputed[part], rtol=0.01)
    # predicting does not change the model
    np.testing.assert_array_equal(model.components_, components)


def test_impute_options():
    X = pd.read_csv(REFERENCE / "data" / "macropca.csv")
    model = MacroPCA(n_components=3).fit(X.iloc[:200])
    X_new = X.iloc[200:]
    values = X_new.to_numpy()
    missing = np.isnan(values)
    ddc_flags = model.ddc_.predict(X_new)
    only_missing = model.impute(X_new, kind="na")
    assert isinstance(only_missing, pd.DataFrame) and only_missing.index.equals(X_new.index)
    np.testing.assert_array_equal(only_missing.to_numpy()[~missing], values[~missing])
    assert not only_missing.isna().any().any()
    # the missing cells and the cells flagged by DDC are imputed, the others are kept
    full = model.impute(X_new, kind="full").to_numpy()
    np.testing.assert_array_equal(full[~(missing | ddc_flags)], values[~(missing | ddc_flags)])
    assert np.all(full[ddc_flags] != values[ddc_flags])
    # by default, rows with a large orthogonal distance keep their flagged cells
    od = model.plot_outlier_map(X_new, return_distances=True)[1]
    far = od > model.od_cutoff_
    assert far.any() and np.all(model.predict_rows(X_new)[far])
    cell = model.impute(X_new).to_numpy()
    np.testing.assert_array_equal(cell[far], only_missing.to_numpy()[far])
    np.testing.assert_array_equal(cell[~far], full[~far])
    with pytest.raises(ValueError, match="kind must be one of"):
        model.impute(X_new, kind="rows")
    plt.close("all")


def test_input_checks_and_sklearn_compatibility():
    X = pd.DataFrame(low_rank(300, 6, 2, seed=3), columns=list("abcdef"))
    X.iloc[:200, 2] = 1.0
    with pytest.raises(ValueError, match=r"Columns \['c'\] have a robust scale"):
        MacroPCA(n_components=2).fit(X)
    X.iloc[:200, 2] = np.arange(200.0)
    model = clone(MacroPCA(n_components=2, maxdir=100)).fit(X)
    assert model.components_.shape == (6, 2) and model.scores_.shape == (300, 2)
    with pytest.raises(ValueError, match="should have 6 columns"):
        model.predict(X.iloc[:, :5])
    with pytest.raises(ValueError, match="alpha"):
        MacroPCA(alpha=0.4).fit(X)
    ax = model.cellmap()
    assert ax is not None
    plt.close("all")
