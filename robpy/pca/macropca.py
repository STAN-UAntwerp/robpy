from __future__ import annotations

import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from scipy.stats import chi2, median_abs_deviation, norm

from robpy.covariance.utils.robustbase_mcd import h_alpha_n, robustbase_mcd
from robpy.outliers.ddc import DDC
from robpy.pca.base import RobustPCA, plot_residual_cellmap
from robpy.univariate._cellwise import est_loc_scale, uni_mcd

# ---------------------------------------------------------------------------- shared helpers


def _trunc_pc(X: np.ndarray, ncomp: int | None = None, center: bool = True) -> dict:
    """Truncated PCA by SVD (``truncPC``): rank, eigenvalues, loadings (sign-flipped so that
    the largest absolute entry is positive) and center."""
    n, d = X.shape
    mu = X.mean(axis=0) if center else np.zeros(d)
    Y = X - mu
    _, s, Vt = np.linalg.svd(Y, full_matrices=False)
    ncomp = min(n, d) if ncomp is None else min(ncomp, n, d)
    s, V = s[:ncomp], Vt[:ncomp].T
    rank = int(np.sum(s > 1e-10))
    if rank == 0:
        raise ValueError("The data has rank zero.")
    V = _flip_columns(V[:, :rank])
    return {"rank": rank, "eigenvalues": s[:rank] ** 2 / (n - 1), "loadings": V, "center": mu}


def _flip_columns(V: np.ndarray) -> np.ndarray:
    """Flip each column so that its largest absolute entry is positive."""
    signs = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
    signs[signs == 0] = 1
    return V * signs


def _uniran(seed: float) -> tuple[float, float]:
    seed = np.floor(seed * 5761) + 999
    quot = np.floor(seed / 65536)
    seed = np.floor(seed) - np.floor(quot * 65536)
    return seed, seed / 65536


def _make_directions(X: np.ndarray, ndirect: int, all_pairs: bool) -> np.ndarray:
    """Differences of pairs of rows (``makeDirections``): all pairs, or ndirect pairs drawn by
    the deterministic pseudo-random generator of cellWise."""
    n = X.shape[0]
    if all_pairs:
        i, j = np.triu_indices(n, k=1)
        return X[i] - X[j]
    B = np.zeros((ndirect, X.shape[1]))
    seed = 0.0
    for r in range(ndirect):
        chosen: list[int] = []
        for _ in range(2):
            seed, random = _uniran(seed)
            number = int(np.floor(random * n))
            while number in chosen:
                seed, random = _uniran(seed)
                number = int(np.floor(random * n))
            chosen.append(number)
        B[r] = X[chosen[0]] - X[chosen[1]]
    return B


def _max_angle(P1: np.ndarray, P2: np.ndarray) -> float:
    """Largest principal angle between two subspaces, as a fraction of pi / 2 (``maxAngle``)."""
    M = P1.T @ P2 @ P2.T @ P1
    smallest = min(np.min(np.linalg.eigvalsh(M)), 1.0)
    return float(np.arccos(np.sqrt(max(smallest, 0.0))) / (np.pi / 2))


def _od_cutoff(od: np.ndarray, crit: float, alpha: float) -> float:
    """Cutoff of the orthogonal distances (``critOD`` with the univariate MCD): OD^(2/3) is
    approximately normal."""
    mcd = uni_mcd(od ** (2 / 3), alpha)
    return float((mcd["loc"] + mcd["scale"] * norm.ppf(crit)) ** 1.5)


def _subset_directions(Xci: np.ndarray, maxdir: int, alpha: float) -> np.ndarray:
    """Outlyingness of each row (the largest robustly standardized projection) on directions
    through pairs of rows, as in step 2 of MacroPCA."""
    n = Xci.shape[0]
    all_directions = n * (n - 1) // 2
    ndir = min(maxdir, all_directions)
    B = _make_directions(Xci, ndir, ndir == all_directions)
    norms = np.linalg.norm(B, axis=1)
    B = B[norms > 1e-12] / norms[norms > 1e-12, None]
    Y = Xci @ B.T
    loc, scale = est_loc_scale(Y, "mcd", alpha=alpha)
    for j in np.flatnonzero(scale < 1e-12):
        weights = uni_mcd(Y[:, j], alpha)["weights"]
        if np.linalg.matrix_rank(Xci[weights]) == 1:
            raise ValueError(f"At least {int(weights.sum())} observations are identical.")
    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.abs((Y - loc) / scale)
    return Z.max(axis=1)


def _final_scatter(scores: np.ndarray, mah: np.ndarray, alpha: float, objective: float):
    """Center and scatter of the scores: the deterministic MCD if its criterion beats the
    projection pursuit subset, else the reweighted covariance."""
    n1, k = scores.shape
    mcd = robustbase_mcd(scores, alpha=alpha, deterministic=True)
    # as in cellWise, the log determinant of the MCD is compared with the product of the
    # eigenvalues
    if mcd.crit < objective + 1e-16:
        return mcd.center, np.atleast_2d(mcd.cov)
    mah = mah / (np.median(mah) / chi2.ppf(0.5, k))
    keep = mah <= chi2.ppf(0.975, k)
    return scores[keep].mean(axis=0), np.atleast_2d(np.cov(scores[keep], rowvar=False, bias=True))


def _project_subset(X: np.ndarray, svd: dict, k: int, alpha: float):
    """Step 5 of MacroPCA: concentration steps on the scores of the rows of X (the final
    subset) in the subspace of the PCA ``svd``, followed by the MCD of the scores. Returns the
    center, the loadings and the eigenvalues."""
    center = svd["center"].copy()
    rotation = svd["loadings"][:, :k]
    n1 = X.shape[0]
    h1 = h_alpha_n(alpha, n1, k)
    scores = ((X - svd["center"]) @ svd["loadings"])[:, :k]
    mah = np.sum(scores**2 / svd["eigenvalues"][:k], axis=1)
    old_objective = objective = np.prod(svd["eigenvalues"][:k])
    for _ in range(100):
        subset = scores[np.argsort(mah, kind="stable")[:h1]]
        svd = _trunc_pc(subset, ncomp=k)
        objective = np.prod(svd["eigenvalues"])
        scores = (scores - svd["center"]) @ svd["loadings"]
        center = center + svd["center"] @ rotation.T
        rotation = rotation @ svd["loadings"]
        mah = np.sum(scores**2 / svd["eigenvalues"], axis=1)
        if svd["rank"] == k and abs(old_objective - objective) < 1e-12:
            break
        old_objective = objective
        if svd["rank"] < k:
            k = svd["rank"]
    final_center, final_cov = _final_scatter(scores, mah, h1 / n1, objective)
    eigenvalues, vectors = np.linalg.eigh(final_cov)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = eigenvalues[order], vectors[:, order]
    center = center + final_center @ rotation.T
    return center, _flip_columns(rotation @ vectors), eigenvalues


def _check_nonzero_scales(X: np.ndarray, names=None):
    """Raise an error for columns whose MAD is (almost) zero, which ``cellWise::checkDataSet``
    would remove (``precScale = 1e-12``)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-nan columns
        mads = median_abs_deviation(X, axis=0, nan_policy="omit", scale="normal")
    zero = np.flatnonzero(~(mads > 1e-12))
    if zero.size > 0:
        labels = list(np.asarray(names)[zero]) if names is not None else zero.tolist()
        raise ValueError(
            f"Columns {labels} have a robust scale (MAD) of (almost) zero: more than half of "
            "their values are equal. Leave them out of the PCA (cellWise drops them with "
            "checkDataSet)."
        )


# ---------------------------------------------------------------------------- MacroPCA


@dataclass
class _Imputations:
    """The three imputed versions of the (standardized) data of MacroPCA."""

    na: np.ndarray  # missing cells imputed (NAimp)
    cells: np.ndarray  # flagged and missing cells imputed, except in casewise outliers (Cellimp)
    full: np.ndarray  # flagged and missing cells imputed in all rows (Fullimp)


class MacroPCA(RobustPCA):
    def __init__(
        self,
        n_components: int | None = None,
        kmax: int = 10,
        alpha: float = 0.5,
        scale: bool | np.ndarray = True,
        maxdir: int = 250,
        distprob: float = 0.99,
        maxiter: int = 20,
        tol: float = 0.005,
        variance_explained: float = 0.8,
        ddc_kwargs: dict | None = None,
    ):
        """MacroPCA of Hubert, Rousseeuw & Van den Bossche (2019): PCA that is robust against
        cellwise and casewise (rowwise) outliers and allows missing values, following the R
        implementation ``MacroPCA`` and ``MacroPCApredict`` in the package cellWise (version
        2.5.7) with the defaults of ``MacroPCApars``.

        MacroPCA starts with DDC: the cells it flags and the missing cells are imputed by their
        DDC predictions. The columns are then robustly scaled, an h-subset of the least
        outlying rows is found by projection pursuit on directions through pairs of rows, and
        the subspace of the h-subset is refined by iteratively imputing the flagged and missing
        cells by their fit (at most ``maxiter`` times) and by concentration steps and an MCD of
        the scores. Rows are flagged as casewise outliers when their orthogonal distance (OD)
        to the subspace or their score distance (SD) inside it exceeds its cutoff, and cells
        when their standardized residual exceeds the cell cutoff of DDC.

        New rows are predicted as ``MacroPCApredict`` does: their cells are flagged and imputed
        by the fitted DDC, the flagged and missing cells are imputed iteratively in the fitted
        subspace, and the distances and residuals use the fitted center, loadings, scales and
        cutoffs. As in cellWise, the iterations stop when the mean change of all imputed cells
        of the new data is small, so the imputations of a row can depend slightly on the other
        rows predicted with it.

        Deviations from cellWise: ``checkDataSet`` is not applied (columns with a zero robust
        scale raise an error, discrete columns are rejected by DDC, and rows or columns with
        many missing values are kept), a fixed center (``MacroPCApars$center``) is not
        supported, and in the cell imputation of new data (``impute(X, "cell")``) the
        casewise outliers keep their flagged cells as intended, which ``MacroPCApredict``
        does elementwise instead of rowwise.

        Args:
            n_components (int | None, optional): Number of principal components k. If None, k
                is chosen as in cellWise's ``MacroPCA(k = 0)``: the smallest k whose
                cumulative explained variance in the h-subset is at least
                ``variance_explained``, among at most ``kmax`` components (see
                ``explained_variance_table_``). Defaults to None.
            kmax (int, optional): Maximal number of principal components. Defaults to 10.
            alpha (float, optional): Coverage, the fraction of rows that determine the fit
                (between 0.5 and 1). Defaults to 0.5.
            scale (bool | np.ndarray, optional): Whether to divide the columns by their robust
                scale (the ``1stepM`` scale of cellWise), or the column scales to use. Defaults
                to True.
            maxdir (int, optional): Maximal number of directions for the projection pursuit.
                The directions go through pairs of rows chosen by the deterministic generator
                of cellWise, so the result does not depend on a random seed. Defaults to 250.
            distprob (float, optional): Probability that sets the cutoffs of the orthogonal and
                score distances. Defaults to 0.99.
            maxiter (int, optional): Maximal number of iterations of the imputation of the
                flagged and missing cells. Defaults to 20.
            tol (float, optional): Tolerance of these iterations. Defaults to 0.005.
            variance_explained (float, optional): Fraction of explained variance for the
                choice of k when ``n_components`` is None. Defaults to 0.8, as suggested by
                cellWise.
            ddc_kwargs (dict | None, optional): Arguments of the DDC of the first step (see
                :class:`~robpy.outliers.DDC`). Its ``chi2_quantile`` (default 0.99) also sets
                the cutoff of the standardized residuals for flagging cells. Defaults to None
                (the defaults of DDC, which are those of cellWise).

        Attributes:
            n_components_ (int): Number of principal components k.
            center_ (np.ndarray): Center of the data (also ``location_``).
            scale_ (np.ndarray): Column scales (all 1 with ``scale=False``).
            components_ (np.ndarray): Loadings of shape (n_features, k), for the scaled data
                ``X / scale_``.
            explained_variance_ (np.ndarray): Eigenvalues, the robust variances of the scores.
            explained_variance_table_ (pd.DataFrame | None): When ``n_components`` is None, the
                eigenvalues of the h-subset and their cumulative fraction of the total variance,
                from which k was chosen (``MacroPCA`` with ``k = 0``).
            scores_ (np.ndarray): Scores of the training data with imputed missing cells.
            orthogonal_distances_ (np.ndarray): Orthogonal distances of the training rows (OD).
            score_distances_ (np.ndarray): Score distances of the training rows (SD).
            od_cutoff_ (float): Cutoff of the orthogonal distances.
            sd_cutoff_ (float): Cutoff of the score distances, sqrt(chi2_k(distprob)).
            row_outliers_ (np.ndarray): Boolean array (n_samples,), True for rows with OD or SD
                above its cutoff (``highOD`` or ``highSD``).
            standardized_residuals_ (np.ndarray): Residuals of the cells with respect to the fit
                of their row, divided by ``residual_scale_`` (nan for missing cells;
                ``stdResid``).
            cellwise_outliers_ (np.ndarray): Boolean array (n_samples, n_features), True for
                cells whose absolute standardized residual exceeds the cell cutoff
                (``indcells``).
            residual_scale_ (np.ndarray): Robust scale of the residuals of each column.
            X_imputed_ (np.ndarray): Training data with the missing cells and the cells flagged by
                DDC imputed by their fit, except in the rows outside the final subset of the
                fit, where only the missing cells are imputed (``Cellimp$Xci``).
            X_na_imputed_ (np.ndarray): Training data with only the missing cells imputed
                (``X.NAimp``).
            X_full_imputed_ (np.ndarray): Training data with the missing cells and the cells
                flagged by DDC imputed in all rows (``Fullimp$Xfi``).
            ddc_ (DDC): The fitted DDC of the first step.
            h_ (int): Size of the h-subset.
            n_iter_ (int): Number of iterations of the imputation.

        References:
            - Hubert, M., Rousseeuw, P. J., & Van den Bossche, W. (2019). MacroPCA: An
              all-in-one PCA method allowing for missing values as well as cellwise and rowwise
              outliers. Technometrics, 61(4), 459-473.
            - Raymaekers, J., & Rousseeuw, P. J. (2023). cellWise: Analyzing Data with Cellwise
              Outliers. R package version 2.5.7.
        """
        super().__init__(n_components=n_components)
        self.kmax = kmax
        self.alpha = alpha
        self.scale = scale
        self.maxdir = maxdir
        self.distprob = distprob
        self.maxiter = maxiter
        self.tol = tol
        self.variance_explained = variance_explained
        self.ddc_kwargs = ddc_kwargs

    # ------------------------------------------------------------------------ fit

    def fit(self, X: np.ndarray | pd.DataFrame, y=None) -> MacroPCA:
        """Fit MacroPCA on X (missing values allowed; infinite values are treated as missing).

        Args:
            X (np.ndarray | pd.DataFrame): Data of shape (n_samples, n_features).
        """
        X = self._check_fit_data(X)
        n, d = X.shape
        if not 0.5 <= self.alpha <= 1:
            raise ValueError("alpha must be between 0.5 and 1.")
        if self.kmax < 1:
            raise ValueError("kmax must be at least 1.")
        kmax = min(self.kmax, d)
        k = 0 if self.n_components is None else int(self.n_components)
        if k < 0:
            raise ValueError("n_components must be positive or None.")
        if k > kmax:
            warnings.warn(f"n_components = {k} is larger than kmax = {kmax}; it is set to {kmax}.")
            k = kmax

        # step 1: DDC; impute the flagged and missing cells by their DDC predictions
        self.ddc_ = DDC(**(self.ddc_kwargs or {})).fit(pd.DataFrame(X))
        missing = np.isnan(X)
        imputed_cells = self.ddc_.cellwise_outliers_ | missing
        self.scale_ = self._column_scales_fit(X)
        XO = X / self.scale_
        X_ddc = np.where(imputed_cells, self.ddc_.rescaled_predictions_, X) / self.scale_
        X_na = np.where(missing, X_ddc, XO)
        full_rank = _trunc_pc(X_ddc)["rank"]

        self.explained_variance_table_ = None
        if k == 0:
            subset, _ = self._initial_subset(X_ddc, X_na, h_alpha_n(self.alpha, n, kmax))
            k = self._choose_k(X_ddc[subset], kmax)
        h = h_alpha_n(self.alpha, n, k)
        H0, outlying_rows = self._initial_subset(X_ddc, X_na, h)

        # step 3: iteratively impute the flagged and missing cells by their fit in the
        # subspace of the h-subset
        Xci = X_ddc.copy()
        svd = _trunc_pc(Xci[H0], ncomp=kmax)
        k = min(k, svd["rank"])
        P, center_h = svd["loadings"][:, :k], svd["center"]
        n_iter = 0
        if imputed_cells.any() and self.maxiter > 0:
            angle = 100.0
            while n_iter < self.maxiter and angle > self.tol:
                n_iter += 1
                previous = P
                fit = (Xci - center_h) @ P @ P.T + center_h
                Xci[imputed_cells] = fit[imputed_cells]
                svd = _trunc_pc(Xci[H0], ncomp=k)
                k = min(k, svd["rank"])
                P, center_h = svd["loadings"][:, :k], svd["center"]
                angle = _max_angle(P, previous)
        fit = (Xci - center_h) @ P @ P.T + center_h
        Xci[imputed_cells] = fit[imputed_cells]
        X_na[missing] = Xci[missing]
        X_full = Xci.copy()

        # step 4: if k is smaller than the rank, the final subset are the rows with a small
        # orthogonal distance; else it is the h-subset (and, as in cellWise, the PCA of the
        # last iteration is used)
        in_subset = np.isin(np.arange(n), H0)
        if k < full_rank:
            Xci = np.where(in_subset[:, None], X_full, X_na)
            residuals = (Xci - center_h) - (Xci - center_h) @ P @ P.T
            od = np.linalg.norm(residuals, axis=1)
            mcd = uni_mcd(od ** (2 / 3), self.alpha)
            cutoff = np.sqrt(norm.ppf(self.distprob, mcd["loc"], mcd["scale"]) ** 3)
            in_subset = od <= cutoff
            in_subset[outlying_rows] = False
            svd = _trunc_pc(X_full[in_subset], ncomp=k)
            k = min(svd["rank"], k)
        X_cells = np.where(in_subset[:, None], X_full, X_na)

        # step 5: concentration steps and MCD of the scores of the final subset
        center, loadings, eigenvalues = _project_subset(X_full[in_subset], svd, k, self.alpha)
        self.n_components_ = k = loadings.shape[1]
        self.components_ = loadings
        self.explained_variance_ = eigenvalues
        self._center_scaled = center
        self.center_ = self.location_ = center * self.scale_
        self.h_ = h
        self.n_iter_ = n_iter
        self._full_rank = full_rank
        self._set_training_results(X, _Imputations(X_na, X_cells, X_full), imputed_cells, in_subset)
        return self

    def _check_fit_data(self, X) -> np.ndarray:
        names = np.asarray(X.columns, dtype=object) if isinstance(X, pd.DataFrame) else None
        X = np.array(X, dtype=float)
        if X.ndim != 2 or X.shape[1] < 2:
            raise ValueError("X must be a 2D array with at least 2 columns.")
        X[np.isinf(X)] = np.nan
        self.n_features_in_ = X.shape[1]
        _check_nonzero_scales(X, names)
        return X

    def _column_scales_fit(self, X: np.ndarray) -> np.ndarray:
        d = X.shape[1]
        if isinstance(self.scale, (bool, np.bool_)):
            return est_loc_scale(X, "1stepM")[1] if self.scale else np.ones(d)
        scale = np.asarray(self.scale, dtype=float).ravel()
        if scale.size != d or not np.all(scale > 0):
            raise ValueError(f"scale must be a boolean or {d} positive column scales.")
        return scale

    def _initial_subset(self, X_ddc: np.ndarray, X_na: np.ndarray, h: int):
        """Step 2: the h rows with the smallest outlyingness, leaving out the rows flagged by
        DDC that are among its n - h most outlying ones. The outlyingness is computed on the
        DDC-imputed data in the h rows with the fewest flagged cells and on the data with
        imputed missing cells in the other rows. Returns the h-subset and the left-out rows."""
        n, d = X_ddc.shape
        flagged = self.ddc_.cellwise_outliers_
        Ti = self.ddc_.row_scores_
        flagged_rows = np.flatnonzero(np.abs(Ti) > np.sqrt(chi2.ppf(0.99, 1)))
        most_outlying = np.argsort(-np.abs(Ti), kind="stable")[: n - h]
        outlying_rows = np.intersect1d(most_outlying, flagged_rows)
        cells_per_row = flagged.sum(axis=1).astype(float)
        cells_per_row[outlying_rows] = d
        few_cells = np.argsort(cells_per_row, kind="stable")[:h]
        Xci = X_na.copy()
        Xci[few_cells] = X_ddc[few_cells]
        outlyingness = _subset_directions(Xci, self.maxdir, self.alpha)
        H0 = np.argsort(outlyingness, kind="stable")
        return H0[~np.isin(H0, outlying_rows)][:h], outlying_rows

    def _choose_k(self, Xh: np.ndarray, kmax: int) -> int:
        """The choice of k of ``MacroPCA(k = 0)``: the smallest k with a cumulative explained
        variance of at least ``variance_explained`` in the initial h-subset."""
        svd = _trunc_pc(Xh)
        kmax = min(kmax, svd["rank"])
        eigenvalues = svd["eigenvalues"]
        small = np.flatnonzero(eigenvalues / eigenvalues[0] <= 0.001)
        k = min(svd["rank"], small[0] + 1, kmax) if small.size > 0 else min(svd["rank"], kmax)
        cumulative = np.cumsum(eigenvalues[:k]) / eigenvalues.sum()
        self.explained_variance_table_ = pd.DataFrame(
            {"eigenvalue": eigenvalues[:k], "cumulative_fraction": cumulative},
            index=pd.RangeIndex(1, k + 1, name="k"),
        )
        if cumulative[-1] > self.variance_explained:
            return int(np.flatnonzero(cumulative >= self.variance_explained)[0] + 1)
        warnings.warn(
            f"The first {k} components explain only {cumulative[-1]:.1%} of the variance, less "
            f"than {self.variance_explained:.0%}; k = {k} is used. Consider a larger kmax."
        )
        return k

    def _set_training_results(self, X, imputed: _Imputations, imputed_cells, in_subset):
        """Distances, flags and standardized residuals of the training data (with cellWise's
        conventions: the cutoff of the OD comes from the cell-imputed data)."""
        XO = X / self.scale_
        center, P = self._center_scaled, self.components_
        k, d = P.shape[1], P.shape[0]
        od_cells, _ = self._distances(imputed.cells)
        self.od_cutoff_ = (
            _od_cutoff(od_cells, self.distprob, self.alpha) if k != self._full_rank else 0.0
        )
        self.sd_cutoff_ = float(np.sqrt(chi2.ppf(self.distprob, k)))
        self.scores_ = (imputed.na - center) @ P
        self.orthogonal_distances_, self.score_distances_ = self._distances(imputed.na)
        self.row_outliers_ = (self.orthogonal_distances_ > self.od_cutoff_) | (
            self.score_distances_ > self.sd_cutoff_
        )
        if k < self._full_rank:
            residuals = XO - center - self.scores_ @ P.T
            self.residual_scale_ = est_loc_scale(residuals, "1stepM", center=False)[1]
            self.standardized_residuals_ = residuals / self.residual_scale_
        else:
            self.residual_scale_ = np.zeros(d)
            self.standardized_residuals_ = np.where(np.isnan(XO), np.nan, 0.0)
        self.cellwise_outliers_ = self._flag_cells(self.standardized_residuals_)
        self.X_na_imputed_, self.X_imputed_, self.X_full_imputed_ = self._unscale(
            X, imputed, imputed_cells, in_subset
        )

    def _unscale(self, X, imputed: _Imputations, imputed_cells, keep_cells):
        """The imputed data on the original scale, with the other cells exactly as in X:
        missing cells imputed; flagged and missing cells imputed in the rows of
        ``keep_cells``, else only the missing ones; flagged and missing cells imputed."""
        missing = np.isnan(X)
        na = np.where(missing, imputed.na * self.scale_, X)
        full = np.where(imputed_cells, imputed.full * self.scale_, X)
        return na, np.where(keep_cells[:, None], full, na), full

    def _distances(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Orthogonal and score distances of (scaled, imputed) data (``pca.distancesNew``)."""
        center, P, eigenvalues = self._center_scaled, self.components_, self.explained_variance_
        scores = (X - center) @ P
        od = np.linalg.norm(X - center - scores @ P.T, axis=1)
        rank = np.linalg.matrix_rank(np.diag(eigenvalues))
        sd = np.sqrt(np.sum(scores[:, :rank] ** 2 / eigenvalues[:rank], axis=1))
        return od, sd

    def _flag_cells(self, standardized_residuals: np.ndarray) -> np.ndarray:
        """Cells beyond the cutoff sqrt(chi2_1(tolProb)) of DDC (``chi2_quantile``)."""
        with np.errstate(invalid="ignore"):
            return np.abs(standardized_residuals) > self.ddc_._quantile_cutoff

    # ------------------------------------------------------------------------ new data

    def _predict_new(self, X) -> dict:
        """``MacroPCApredict``: DDC flags and imputations of the new rows with the fitted DDC,
        followed by the iterative imputation of the flagged and missing cells in the fitted
        subspace, the distances and the standardized residuals."""
        if not hasattr(self, "components_"):
            raise ValueError("Model not fitted yet.")
        X = np.array(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X should have {self.n_features_in_} columns, got {X.shape[1]}.")
        X[np.isinf(X)] = np.nan
        flags, _, estimates = self.ddc_._predict_cells(pd.DataFrame(X))
        missing = np.isnan(X)
        imputed_cells = flags | missing
        XO = X / self.scale_
        X_full = np.where(imputed_cells, estimates / self.scale_, XO)
        center, P = self._center_scaled, self.components_
        if imputed_cells.any() and self.maxiter > 0:
            change, n_iter = 2 * self.tol, 0
            while n_iter < self.maxiter and change > self.tol:
                n_iter += 1
                previous = X_full[imputed_cells]
                fit = (X_full - center) @ P @ P.T + center
                X_full[imputed_cells] = fit[imputed_cells]
                change = np.mean((X_full[imputed_cells] - previous) ** 2)
        X_na = np.where(missing, X_full, XO)
        scores = (X_na - center) @ P
        od, sd = self._distances(X_na)
        high_od, high_sd = od > self.od_cutoff_, sd > self.sd_cutoff_
        with np.errstate(divide="ignore", invalid="ignore"):
            residuals = (XO - center - scores @ P.T) / self.residual_scale_
        if self.n_components_ >= self._full_rank:
            residuals = np.where(missing, np.nan, 0.0)
        na, cells, full = self._unscale(
            X, _Imputations(X_na, None, X_full), imputed_cells, ~high_od
        )
        return {
            "scores": scores,
            "orthogonal_distances": od,
            "score_distances": sd,
            "row_outliers": high_od | high_sd,
            "standardized_residuals": residuals,
            "cellwise_outliers": self._flag_cells(residuals),
            "na": na,
            "cells": cells,
            "full": full,
        }

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Flag the cellwise outliers of (new) data with the fitted model
        (``MacroPCApredict``, ``indcells``).

        Returns:
            np.ndarray: Boolean array of shape (n_samples, n_features).
        """
        return self._predict_new(X)["cellwise_outliers"]

    def predict_rows(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Flag the casewise outliers of (new) data: rows whose orthogonal or score distance
        exceeds its cutoff (``highOD`` or ``highSD`` of ``MacroPCApredict``).

        Returns:
            np.ndarray: Boolean array of shape (n_samples,).
        """
        return self._predict_new(X)["row_outliers"]

    def standardized_residuals(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Standardized residuals of the cells of (new) data with respect to the fit of their
        row (``stdResid``; nan for missing cells)."""
        return self._predict_new(X)["standardized_residuals"]

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Scores of (new) data, after imputing their missing cells (``MacroPCApredict``,
        ``scores``). Flagged cells are imputed only to compute the missing ones."""
        return self._predict_new(X)["scores"]

    def impute(self, X: np.ndarray | pd.DataFrame, kind: str = "cell") -> np.ndarray | pd.DataFrame:
        """Impute cells of (new) data by their fit in the robust subspace, given the other
        cells of the row (``MacroPCApredict``). As in cellWise, the imputed cells are the
        missing cells and the cells flagged by the DDC step (``ddc_.predict(X)``), which need
        not be the cells flagged by :meth:`predict` (those come from the residuals of the PCA
        fit).

        Args:
            X (np.ndarray | pd.DataFrame): Data with the columns used in fit.
            kind (str, optional): Which imputation (named as in cellWise):

                - ``"cell"`` (default, ``Cellimp``): the missing cells and the cells flagged by
                  DDC, except in rows whose orthogonal distance exceeds its cutoff (casewise
                  outliers away from the subspace), where only the missing cells are imputed;
                - ``"na"`` (``NAimp``): only the missing cells;
                - ``"full"`` (``Fullimp``): the missing cells and the cells flagged by DDC, in
                  all rows.

        Returns:
            np.ndarray | pd.DataFrame: The imputed data, a DataFrame if X is one. The other
            cells are returned unchanged.
        """
        keys = {"cell": "cells", "na": "na", "full": "full"}
        if kind not in keys:
            raise ValueError(f"kind must be one of {list(keys)}.")
        imputed = self._predict_new(X)[keys[kind]]
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(imputed, index=X.index, columns=X.columns)
        return imputed

    def project(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Fit of (new) data in the robust subspace, on the scale of the data (after imputing
        their missing cells), minus the center."""
        return (self.transform(X) @ self.components_.T) * self.scale_

    def cellmap(
        self,
        X: np.ndarray | pd.DataFrame | None = None,
        figsize: tuple[int, int] = (7, 10),
        ax: Axes | None = None,
    ) -> Axes:
        """Residual cellmap: the standardized residuals of the training data (or of new data
        X), colored as in :meth:`robpy.outliers.DDC.cellmap`."""
        residuals = self.standardized_residuals_ if X is None else self.standardized_residuals(X)
        return plot_residual_cellmap(
            residuals,
            columns=list(X.columns) if isinstance(X, pd.DataFrame) else None,
            rows=list(X.index) if isinstance(X, pd.DataFrame) else None,
            figsize=figsize,
            ax=ax,
        )

    def plot_outlier_map(
        self,
        X: np.ndarray | pd.DataFrame,
        figsize: tuple[int, int] = (4, 4),
        return_distances: bool = False,
    ) -> None | tuple[np.ndarray, np.ndarray, float, float]:
        """Outlier map of (new) data: orthogonal distance versus score distance, with their
        cutoffs.

        Returns:
            None | tuple: With ``return_distances``, the score distances, orthogonal distances
            and their cutoffs.
        """
        result = self._predict_new(X)
        _, ax = plt.subplots(1, 1, figsize=figsize)
        ax.scatter(result["score_distances"], result["orthogonal_distances"])
        ax.set_xlabel("Score distance")
        ax.set_ylabel("Orthogonal distance")
        ax.axvline(self.sd_cutoff_, color="r", linestyle="--")
        ax.axhline(self.od_cutoff_, color="r", linestyle="--")
        if return_distances:
            return (
                result["score_distances"],
                result["orthogonal_distances"],
                self.sd_cutoff_,
                self.od_cutoff_,
            )
