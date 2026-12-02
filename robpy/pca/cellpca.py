from __future__ import annotations

import logging
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import chi2, norm

from robpy.covariance.utils.robustbase_mcd import h_alpha_n, robustbase_mcd
from robpy.outliers.ddc import DDC
from robpy.pca._cellpca_constants import RHO2_PAR, RHO2_PAR_FAST
from robpy.pca.base import RobustPCA, plot_residual_cellmap
from robpy.pca.macropca import (
    _check_nonzero_scales,
    _max_angle,
    _project_subset,
    _subset_directions,
    _trunc_pc,
)
from robpy.univariate._cellwise import uni_mcd
from robpy.utils.rho import calculate_q1q2, rho_tanh, weight_tanh  # noqa: F401


logger = logging.getLogger(__name__)


def _chi_wrap(x, b=1.5, c=4.0, A=0.5536433, B=0.8167726, k=6.580856, a=0.2516216):
    """Chi function of the wrapping M-estimator of scale (``chiWrap``)."""
    ax = np.abs(x)
    with np.errstate(divide="ignore", invalid="ignore"):
        middle = np.sqrt(A * (k - 1)) * np.tanh(
            0.5 * np.sqrt((k - 1) * B**2 / A) * (np.log(c) - np.log(ax))
        )
    out = np.where(ax <= b, x**2 - 1 + a, middle)
    return np.where(ax >= c, 0.0, out)


def scale_tanh(u: np.ndarray, max_iter: int = 100, tol: float = 1e-6) -> float:
    """Wrapping M-estimator of scale around zero (``scale_tanh_new``), started from the
    normalized median absolute value; missing values are ignored."""
    u = np.asarray(u, dtype=float)
    u = u[np.isfinite(u)]
    n = u.size
    s0 = np.median(np.abs(u)) / 0.6745
    if s0 < np.finfo(float).eps:
        return 0.0
    for _ in range(max_iter):
        s1 = s0 * (np.sum(_chi_wrap(u / s0)) + n) / n
        err = abs(s1 - s0) / s0
        s0 = s1
        if err <= tol:
            break
    return float(s0)


def rho2_parameters(p: int, fast: bool = False) -> tuple:
    """Tuning constants (b, c, q1, q2) of the rowwise rho function for p variables
    (``get_tuning_const_rho2``; ``fast`` for ``get_tuning_const_rho2_fast``)."""
    d = int(np.ceil(min(p / 2, 10)))
    return tuple((RHO2_PAR_FAST if fast else RHO2_PAR)[d - 1])


# ---------------------------------------------------------------------------- MacroPCA start


@dataclass
class _MacroPCAModel:
    """The parts of a MacroPCA fit that cellPCA uses."""

    ddc: DDC
    k: int
    loadings: np.ndarray
    center: np.ndarray
    eigenvalues: np.ndarray
    scores: np.ndarray = field(repr=False)


def _macropca(X: np.ndarray, k: int, alpha: float = 0.5, maxdir: int = 250) -> _MacroPCAModel:
    """MacroPCA as used to start cellPCA (``new_macropca`` with ``kmax = k + 1``, no scaling,
    DDC with ``tolProb = 0.99``); returns the scores of the fully imputed data (``scoresfi``),
    the loadings and the center. ``checkDataSet`` is not applied."""
    n, d = X.shape
    kmax = min(k + 1, d)
    h = h_alpha_n(alpha, n, k)
    ddc = DDC(chi2_quantile=0.99, min_unique_values=0).fit(pd.DataFrame(X))
    Ti = ddc.row_scores_
    flagged_rows = np.flatnonzero(np.abs(Ti) > np.sqrt(chi2.ppf(0.99, 1)))
    most_outlying = np.argsort(-np.abs(Ti), kind="stable")[: n - h]
    indrows2 = np.intersect1d(most_outlying, flagged_rows)

    missing = np.isnan(X)
    imputed_cells = ddc.cellwise_outliers_ | missing
    ddc_imputed = ddc.impute(pd.DataFrame(X)).to_numpy()
    Xci = np.where(imputed_cells, ddc_imputed, X)
    Xnai = np.where(missing, Xci, X)
    XOimp = Xci.copy()
    Xind = imputed_cells
    full_rank = _trunc_pc(Xci)["rank"]

    cells_per_row = ddc.cellwise_outliers_.sum(axis=1).astype(float)
    cells_per_row[indrows2] = d
    h_rows = np.argsort(cells_per_row, kind="stable")[:h]
    other_rows = np.setdiff1d(np.arange(n), h_rows)
    Xci[other_rows] = Xnai[other_rows]

    outlyingness = _subset_directions(Xci, maxdir, alpha)
    H0 = np.argsort(outlyingness, kind="stable")
    H0 = H0[~np.isin(H0, indrows2)][:h]

    Xci[other_rows] = XOimp[other_rows]
    svd = _trunc_pc(Xci[H0], ncomp=kmax)
    k = min(k, svd["rank"])
    P = svd["loadings"][:, :k]
    center_h = svd["center"]
    if Xind.any():
        previous = P
        for _ in range(20):
            Xhat = (Xci - center_h) @ P @ P.T + center_h
            Xci[Xind] = Xhat[Xind]
            svd = _trunc_pc(Xci[H0], ncomp=k)
            k = min(k, svd["rank"])
            P, center_h = svd["loadings"][:, :k], svd["center"]
            angle = _max_angle(P, previous)
            previous = P
            if angle <= 0.005:
                break
    Xhat = (Xci - center_h) @ P @ P.T + center_h
    Xci[Xind] = Xhat[Xind]
    Xnai[missing] = Xci[missing]
    not_h0 = np.setdiff1d(np.arange(n), H0)
    Xfi = Xci.copy()
    Xci[not_h0] = Xnai[not_h0]

    if k < full_rank:
        residuals = (Xci - center_h) - (Xci - center_h) @ P @ P.T
        od = np.linalg.norm(residuals, axis=1)
        mcd = uni_mcd(od ** (2 / 3), alpha)
        cutoff = np.sqrt(norm.ppf(0.99, mcd["loc"], mcd["scale"]) ** 3)
        h_star = od <= cutoff
        h_star[indrows2] = False
        svd = _trunc_pc(Xfi[h_star], ncomp=k)
        k = min(svd["rank"], k)
    else:
        h_star = np.zeros(n, dtype=bool)
        h_star[H0] = True

    center, loadings, eigenvalues = _project_subset(Xfi[h_star], svd, k, alpha)
    k = loadings.shape[1]
    full_scores = (Xfi - center) @ loadings
    return _MacroPCAModel(ddc, k, loadings, center, eigenvalues, full_scores)


def _macropca_impute(model: _MacroPCAModel, X: np.ndarray) -> np.ndarray:
    """New data with their flagged and missing cells imputed by DDC and by iterative
    projection on the MacroPCA subspace (``MacroPCApredict``, ``Fullimp$Xfi``)."""
    frame = pd.DataFrame(X)
    flags = model.ddc.predict(frame)
    imputed = model.ddc.impute(frame).to_numpy()
    imputed_cells = flags | np.isnan(X)
    Xfi = np.where(imputed_cells, imputed, X)
    P, center = model.loadings, model.center
    if imputed_cells.any():
        for _ in range(20):
            previous = Xfi[imputed_cells]
            Xhat = (Xfi - center) @ P @ P.T + center
            Xfi[imputed_cells] = Xhat[imputed_cells]
            if np.mean((Xfi[imputed_cells] - previous) ** 2) <= 0.005:
                break
    return Xfi


# ---------------------------------------------------------------------------- cellPCA


def _mcd_of_scores(U: np.ndarray, alpha: float, random_state: int | None):
    """MCD of the scores for the principal axes (``rrcov::CovMcd(U, alpha, nsamp = 2000)``).
    A separate function so that tests can substitute the random result of the R code."""
    return robustbase_mcd(U, alpha, random_seed=random_state)


def _cellwise_weights(residuals, scale_1, scale_2, b_1, par, M):
    """Cellwise weights, rowwise deviations and rowwise weights from cell residuals."""
    standardized = residuals / scale_1
    standardized[~np.isfinite(standardized)] = 0.0
    weights_c = weight_tanh(standardized, b=b_1)
    rho = rho_tanh(standardized, b=b_1) * scale_1**2 * M
    rowti = np.sqrt(np.nansum(rho, axis=1) / M.sum(axis=1))
    return weights_c, rowti


def cellpca_objective(X: np.ndarray, X_fit: np.ndarray, b_1: float = 1.5, par=None) -> float:
    """Objective of cellPCA for a fit X_fit of X, with scales computed from the residuals
    (``get_obj``)."""
    n, p = X.shape
    par = rho2_parameters(p) if par is None else par
    M = (~np.isnan(X)).astype(float)
    R = X - X_fit
    scale_1 = np.array([scale_tanh(R[:, j]) for j in range(p)])
    rho = rho_tanh(R / scale_1, b=b_1) * scale_1**2 * M
    m = M.sum(axis=1)
    rowti = np.sqrt(np.nansum(rho, axis=1) / m)
    scale_2 = scale_tanh(rowti)
    return float(scale_2**2 * np.sum(rho_tanh(rowti / scale_2, 1.5, *par) * m) / M.sum())


def _column_scales(X: np.ndarray, scale: bool | np.ndarray) -> np.ndarray:
    """Column scales: none (ones), the wrapping M-scale around the median, or given ones."""
    p = X.shape[1]
    if isinstance(scale, (bool, np.bool_)):
        if not scale:
            return np.ones(p)
        return np.array([scale_tanh(x - np.nanmedian(x)) for x in X.T])
    scale = np.asarray(scale, dtype=float).ravel()
    if scale.size != p or not np.all(scale > 0):
        raise ValueError(f"scale must be a boolean or {p} positive column scales.")
    return scale


class CellPCA(RobustPCA):
    def __init__(
        self,
        n_components: int,
        b_1: float = 1.5,
        tol: float = 1e-6,
        max_iter: int = 1000,
        update_location: bool = True,
        principal_axes: bool = True,
        signflip: bool = True,
        alpha_mcd: float = 0.5,
        random_state: int | None = 0,
        scale: bool | np.ndarray = False,
        quantile: float = 0.99,
    ):
        """Cellwise and casewise robust PCA (cellPCA) of Centofanti, Raymaekers, Rousseeuw &
        Hubert (2025), following the authors' R code (``cellPCA``, ``cellPCA_predict``, and
        ``get_cutoff_rowres_std_CPCA`` and ``enh.outliermap`` for the casewise cutoffs).

        cellPCA fits a k-dimensional subspace by iteratively reweighted least squares with a
        cellwise weight (from the standardized residual of each cell, function rho_1) and a
        rowwise weight (from the total deviation of each row, function rho_2), so that both
        outlying cells and outlying rows are downweighted. Missing values are allowed. It
        starts from MacroPCA. Finally, the principal axes inside the subspace are obtained from
        the MCD of the scores (``principal_axes``).

        A cell is flagged when its absolute standardized residual exceeds
        sqrt(chi2_1(quantile)), and a row when its casewise weight is 0, i.e. when its total
        deviation is beyond the rejection point of rho_2. New rows are fitted with the
        subspace, center and scales held fixed, with the cellwise and casewise weights of the
        same reweighting step. Their fit starts from the projection of their MacroPCA
        imputation on the subspace; the reference code starts from their MacroPCA scores, which
        are coordinates for the MacroPCA loadings and can be far off when the final axes differ
        from those in sign or rotation. The fit of a batch of new rows stops when the relative
        change of all their scores is small, so it can depend slightly on the other rows
        predicted with it.

        To choose the number of components, see :func:`select_k`.

        Args:
            n_components (int): Number of principal components k.
            b_1 (float, optional): Tuning constant of the cellwise rho function. Defaults to
                1.5.
            tol (float, optional): Convergence tolerance of the iterations (``nu``). Defaults
                to 1e-6.
            max_iter (int, optional): Maximum number of iterations. Defaults to 1000.
            update_location (bool, optional): Whether to update the center in the iterations.
                Defaults to True.
            principal_axes (bool, optional): Whether to compute the principal axes and their
                eigenvalues from the MCD of the scores (``V_est``). Defaults to True.
            signflip (bool, optional): Flip the components so that their largest absolute
                entry is positive. Defaults to True.
            alpha_mcd (float, optional): Fraction alpha of the MCD of the scores. Defaults to
                0.5.
            random_state (int | None, optional): Seed of the FastMCD of the scores and of the
                simulated clean data of ``row_cutoffs_``. Defaults to 0.
            scale (bool | np.ndarray, optional): Whether to divide the columns by a robust
                scale (the wrapping M-scale around the median) before the PCA, or the column
                scales to use. The components then refer to ``X / scale_``. Defaults to False,
                as in the reference code.
            quantile (float, optional): Probability that sets the cutoff for flagging cells
                and the first of ``row_cutoffs_``. Defaults to 0.99.

        Attributes:
            n_components_ (int): Number of principal components.
            location_ (np.ndarray): Center of the subspace, on the scale of the data (also
                ``center_``).
            scale_ (np.ndarray): Column scales (all 1 without ``scale``).
            components_ (np.ndarray): Loadings, shape (n_features, n_components), for the
                scaled data ``X / scale_``.
            explained_variance_ (np.ndarray): Eigenvalues of the robust covariance of the scores
                (only with ``principal_axes``).
            scores_ (np.ndarray): Scores of the training data (U).
            weights_cellwise_ (np.ndarray): Cellwise weights (0 for missing cells).
            weights_rowwise_ (np.ndarray): Rowwise weights.
            fitted_ (np.ndarray): Fitted values ``location_ + scale_ * (scores_ @
                components_.T)``.
            X_imputed_ (np.ndarray): Data with outlying cells shrunk towards their fit and
                missing cells replaced by their fit (``Ximp``).
            scale_1_ (np.ndarray): Cellwise scales of the residuals.
            scale_2_ (float): Scale of the rowwise deviations.
            standardized_residuals_ (np.ndarray): Cell residuals divided by their scales
                (``Ri_std``; nan for missing cells).
            rowwise_residuals_ (np.ndarray): Standardized rowwise total deviations
                (``rowres_std``).
            cellwise_outliers_ (np.ndarray): Boolean array (n_samples, n_features), True for
                cells with an absolute standardized residual above sqrt(chi2_1(quantile)).
            row_outliers_ (np.ndarray): Boolean array (n_samples,), True for rows with casewise
                weight 0.
            row_cutoffs_ (tuple[float, float]): Cutoffs of the standardized total deviations
                used by the displays (``enhanced_outlier_map``, ``total_deviation_plot``,
                ``silhouette_plot``): their ``quantile`` and 0.999 quantiles for clean data
                simulated from the fit, as ``get_cutoff_rowres_std_CPCA`` (with numpy's random
                numbers). They are more conservative than the casewise weights. Computed when
                first used.
            mcd_ : The MCD of the scores (center, cov, raw_center, raw_cov).

        References:
            - Centofanti, F., Hubert, M., Raymaekers, J., & Rousseeuw, P. J. (2025). Robust
              principal components by casewise and cellwise weighting. Journal of the American
              Statistical Association.
            - Centofanti, F., Hubert, M., & Rousseeuw, P. J. (2026). Cellwise and casewise
              robust multivariate regression with inference. arXiv:2605.08002.
        """
        super().__init__(n_components=n_components)
        self.b_1 = b_1
        self.tol = tol
        self.max_iter = max_iter
        self.update_location = update_location
        self.principal_axes = principal_axes
        self.signflip = signflip
        self.alpha_mcd = alpha_mcd
        self.random_state = random_state
        self.scale = scale
        self.quantile = quantile

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y=None,
        initial: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
        scale_1: np.ndarray | None = None,
        scale_2: float | None = None,
        rho2_par: tuple | None = None,
    ) -> CellPCA:
        """Fit cellPCA.

        Args:
            X (np.ndarray | pd.DataFrame): Data of shape (n_samples, n_features), may contain
                missing values.
            initial (tuple | None, optional): Initial scores, loadings and center (U0, V0,
                mu0) for the scaled data; by default MacroPCA.
            scale_1, scale_2 (optional): Fixed cellwise and rowwise scales; by default they are
                computed from the initial residuals.
            rho2_par (tuple | None, optional): Tuning constants of rho_2; by default those of
                the reference code for the number of variables.
        """
        X = self._check_fit_data(X)
        n, p = X.shape
        k = self.n_components
        if not 1 <= k <= min(n, p):
            raise ValueError("n_components must be between 1 and min(n_samples, n_features).")
        self.scale_ = _column_scales(X, self.scale)
        X = X / self.scale_
        b_1 = self.b_1
        par = rho2_parameters(p) if rho2_par is None else tuple(rho2_par)

        if initial is None:
            self._macropca = _macropca(X, k)
            U, V, mu = (
                self._macropca.scores[:, :k],
                self._macropca.loadings[:, :k],
                self._macropca.center,
            )
        else:
            self._macropca = None
            U, V, mu = (np.array(a, dtype=float) for a in initial)
        U, V = U.reshape(n, -1), V.reshape(p, -1)

        missing = np.isnan(X)
        M = (~missing).astype(float)
        UVt_old = U @ V.T
        residuals = X - mu - UVt_old
        computed_scale_1 = scale_1 is None
        if computed_scale_1:
            scale_1 = np.array([scale_tanh(residuals[:, j]) for j in range(p)])
        scale_1 = np.asarray(scale_1, dtype=float)
        weights_c, rowti = _cellwise_weights(residuals, scale_1, None, b_1, par, M)
        computed_scale_2 = scale_2 is None
        if computed_scale_2:
            scale_2 = scale_tanh(rowti)
        weights_r = weight_tanh(rowti / scale_2, 1.5, *par)
        W = weights_c * weights_r[:, None] * M
        W[missing] = 0.0
        weights_c[missing] = 0.0
        # missing cells get very outlying values (their weights are zero)
        X = np.where(missing, UVt_old + 1e15 * scale_1, X)

        diff, iteration = np.inf, 1
        while diff > self.tol and iteration <= self.max_iter:
            U, V = self._update_UV(X, mu, U, V, W, weights_c)
            U, V = self._normalize(U, V)
            if self.update_location:
                total = W.sum(axis=0)
                if np.min(total / n) < 1e-5:
                    raise ValueError(f"Variable {np.argmin(total)} has a tiny average weight.")
                mu = np.sum(W * (X - U @ V.T), axis=0) / total
                mu_new = np.sum(W * X, axis=0) / total
                u_new = V.T @ (mu_new - mu)
                mu = mu + V @ u_new
                U = U - u_new
            UVt = U @ V.T
            residuals = X - mu - UVt
            weights_c, rowti = _cellwise_weights(residuals, scale_1, None, b_1, par, M)
            weights_r = weight_tanh(rowti / scale_2, 1.5, *par)
            W = weights_c * weights_r[:, None] * M
            W[missing] = 0.0
            weights_c[missing] = 0.0
            diff = np.sqrt(np.mean((UVt - UVt_old) ** 2)) / (np.sqrt(np.mean(UVt_old**2)) + 1e-20)
            UVt_old = UVt
            iteration += 1
        self.n_iter_ = iteration - 1

        self.scale_1_ = scale_1
        self.scale_2_ = float(scale_2)
        self.rho2_par_ = par
        self.explained_variance_ = None
        self.mcd_ = None
        if self.principal_axes:
            U, V, mu = self._principal_axes(X, U, V, mu, weights_r, missing)
        if self.signflip:
            signs = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
            signs[signs == 0] = 1
            V, U = V * signs, U * signs

        fitted = mu + U @ V.T
        X_imputed = fitted + weights_c * np.where(missing, 0.0, X - fitted)
        X = np.where(missing, np.nan, X)
        residuals = X - mu - U @ V.T
        scale_1_end = (
            np.array([scale_tanh(residuals[:, j]) for j in range(p)])
            if computed_scale_1
            else scale_1
        )
        standardized = residuals / scale_1_end
        self.scale_1_end_ = scale_1_end

        self.n_components_ = V.shape[1]
        self._center_scaled = mu
        self.location_ = self.center_ = mu * self.scale_
        self.components_ = V
        self.scores_ = U
        self.weights_cellwise_ = weights_c
        self.weights_rowwise_ = weights_r
        self.W_ = W
        self.missing_mask_ = M
        self.fitted_ = fitted * self.scale_
        self.X_imputed_ = X_imputed * self.scale_
        self.standardized_residuals_ = standardized
        self.rowwise_residuals_ = self._rowwise_residuals(standardized)
        self.cellwise_outliers_ = self._flag_cells(standardized)
        self.row_outliers_ = weights_r == 0
        self._X_scaled = X
        self._simulation = None
        return self

    def _check_fit_data(self, X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        X = np.array(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array.")
        X[np.isinf(X)] = np.nan
        self.n_features_in_ = X.shape[1]
        _check_nonzero_scales(X, getattr(self, "feature_names_in_", None))
        return X

    @property
    def _column_scales(self) -> np.ndarray:
        return self.scale_

    @staticmethod
    def _update_UV(X, mu, U, V, W, weights_c):
        """One least squares update of V (with the weights W) and of U (with the cellwise
        weights), by generalized inverses (``upUV_geninv``)."""
        X_centered = X - mu
        # one weighted least squares problem per column (for V) and per row (for U), solved
        # together with stacked generalized inverses
        V = _solve_stacked(np.einsum("ni,nj,nl->jil", U, W, U), (W * X_centered).T @ U)
        U = _solve_stacked(
            np.einsum("ji,nj,jl->nil", V, weights_c, V), (weights_c * X_centered) @ V
        )
        return U, V

    @staticmethod
    def _normalize(U, V):
        """Orthonormalize V and adjust U to keep U V' (``normalV``)."""
        u, _, vt = np.linalg.svd(V, full_matrices=False)
        E = u @ vt
        signs = np.sign(np.diag(E.T @ V))
        V2 = E * signs
        return U @ V.T @ V2, V2

    def _principal_axes(self, X, U, V, mu, weights_r, missing):
        """Principal axes and eigenvalues inside the subspace from the MCD of the scores, after
        recomputing the scores of rows with marginally outlying cells (``rotate_V``)."""
        n, p = X.shape
        not_used = np.flatnonzero(weights_r == 0)
        median = np.median(X, axis=0)
        mad = 1.4826 * np.median(np.abs(X - median), axis=0)  # R's mad
        filtered = np.where((X > median + 3 * mad) | (X < median - 3 * mad), np.nan, X)
        update = np.flatnonzero(np.isnan(filtered).any(axis=1))
        update = update[~np.isin(update, not_used)]
        U_new = U.copy()
        if update.size > 0:
            rows = filtered[update]
            if p > 2:
                model = _FixedSubspace(
                    V,
                    mu,
                    self.scale_1_,
                    self.scale_2_,
                    self.b_1,
                    self.rho2_par_,
                    self._macropca,
                    self.max_iter,
                    aligned=False,
                )
                U_new[update] = model.scores(rows, self.tol)
            else:
                U_new[update] = (np.where(np.isnan(rows), 0.0, rows) - mu) @ V
        if 0 < not_used.size < n:
            alpha = min(0.5 * n / (n - not_used.size), 0.8)
            used = np.setdiff1d(np.arange(n), not_used)
            mcd = _mcd_of_scores(U_new[used], alpha, self.random_state)
        else:
            mcd = _mcd_of_scores(U_new, 0.5, self.random_state)
        eigenvalues, V_sub = np.linalg.eigh(mcd.cov)
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues, V_sub = eigenvalues[order], V_sub[:, order]
        mu = mu + V @ mcd.center
        V_new = V @ V_sub
        U = (U - mcd.center) @ V_sub
        signs = np.sign(np.diag(V_new.T @ V))
        self.explained_variance_ = eigenvalues
        self.mcd_ = mcd
        return U * signs, V_new * signs, mu

    # ------------------------------------------------------------------------ flags

    @property
    def _cell_cutoff(self) -> float:
        return float(np.sqrt(chi2.ppf(self.quantile, 1)))

    def _flag_cells(self, standardized_residuals: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return np.abs(standardized_residuals) > self._cell_cutoff

    def _rowwise_residuals(self, standardized_residuals: np.ndarray) -> np.ndarray:
        """Standardized total deviation of each row (``rowres_std``): the root of the mean of
        rho_1 of the standardized residuals of its observed cells, times their squared
        scales, divided by the rowwise scale."""
        observed = np.isfinite(standardized_residuals)
        rho = rho_tanh(standardized_residuals, b=self.b_1) * self.scale_1_end_**2
        return np.sqrt(np.nansum(rho, axis=1) / observed.sum(axis=1)) / self.scale_2_

    def _simulate_clean(self) -> dict:
        """Casewise cutoffs from a clean data set simulated from the fit: min(n, 500) rows of
        the fit plus normal errors with the cellwise residual scales, fitted with the subspace
        held fixed (``get_cutoff_rowres_std_CPCA`` and ``enh.outliermap``, with numpy's random
        numbers)."""
        if self._simulation is None:
            n, p = self.scores_.shape[0], self.components_.shape[0]
            rng = np.random.default_rng(self.random_state)
            n_clean = min(n, 500)
            rows = rng.integers(0, n, size=n_clean)
            errors = rng.normal(size=(n_clean, p)) * self.scale_1_end_
            X_clean = (self.scores_ @ self.components_.T)[rows] + errors + self._center_scaled
            fitted = self._fixed_subspace().predict(X_clean, self.tol)["fitted"]
            residuals = X_clean - fitted
            scale_1 = np.array([scale_tanh(residuals[:, j]) for j in range(p)])
            standardized = residuals / scale_1
            rho = rho_tanh(standardized, b=1.5) * self.scale_1_end_**2
            total = np.sqrt(rho.sum(axis=1) / p)
            total = total / scale_tanh(total)
            quantiles = (self.quantile, max(self.quantile, 0.999))
            self._simulation = {
                "row_cutoffs": tuple(float(np.quantile(total, q)) for q in quantiles),
                "od_cutoff": float(np.quantile(np.linalg.norm(standardized, axis=1), 0.99)),
            }
        return self._simulation

    @property
    def row_cutoffs_(self) -> tuple[float, float]:
        return self._simulate_clean()["row_cutoffs"]

    # ------------------------------------------------------------------------ new data

    def _fixed_subspace(self) -> _FixedSubspace:
        if not hasattr(self, "components_"):
            raise ValueError("Model not fitted yet.")
        return _FixedSubspace(
            self.components_,
            self._center_scaled,
            self.scale_1_,
            self.scale_2_,
            self.b_1,
            self.rho2_par_,
            self._macropca,
            self.max_iter,
            self.mcd_,
        )

    def _check_new_data(self, X) -> np.ndarray:
        X = self._prepare_input(X)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.components_.shape[0]:
            raise ValueError(f"X should have {self.components_.shape[0]} columns.")
        return X / self.scale_

    def _predict_new(self, X) -> dict:
        """``cellPCA_predict`` with the standardized residuals, total deviations and flags."""
        X = self._check_new_data(X)
        result = self._fixed_subspace().predict(X, self.tol)
        X = np.where(np.isinf(X), np.nan, X)
        result["standardized_residuals"] = (X - result["fitted"]) / self.scale_1_end_
        result["rowwise_residuals"] = self._rowwise_residuals(result["standardized_residuals"])
        return result

    def predict_scores(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Scores of new data with fixed subspace, location and scales (``cellPCA_predict``)."""
        return self._fixed_subspace().scores(self._check_new_data(X), self.tol)

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Scores of (new) data, computed robustly with the cellwise weights (as
        ``predict_scores``)."""
        return self.predict_scores(X)

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Flag the cellwise outliers of (new) data: cells whose absolute standardized
        residual with respect to the fixed subspace exceeds sqrt(chi2_1(quantile)).

        Returns:
            np.ndarray: Boolean array of shape (n_samples, n_features).
        """
        return self._flag_cells(self._predict_new(X)["standardized_residuals"])

    def predict_rows(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Flag the casewise outliers of (new) data: rows with casewise weight 0, whose total
        deviation with respect to the fixed subspace is beyond the rejection point of rho_2.

        Returns:
            np.ndarray: Boolean array of shape (n_samples,).
        """
        return self._predict_new(X)["weights_r"] == 0

    def standardized_residuals(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Residuals of the cells of (new) data with respect to their fit in the fixed
        subspace, divided by the cellwise scales (nan for missing cells)."""
        return self._predict_new(X)["standardized_residuals"]

    def impute(self, X: np.ndarray | pd.DataFrame) -> np.ndarray | pd.DataFrame:
        """Impute (new) data as cellPCA does (``Ximp`` of ``cellPCA_predict``): each cell is
        moved towards its fit in the fixed subspace in proportion to 1 minus its cellwise
        weight, so that missing and clearly outlying cells (weight 0) are replaced by their
        fit and inlying cells (weight 1) are kept.

        Returns:
            np.ndarray | pd.DataFrame: The imputed data, a DataFrame if X is one.
        """
        imputed = self._predict_new(X)["X_imputed"] * self.scale_
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(imputed, index=X.index, columns=X.columns)
        return imputed

    # ------------------------------------------------------------------------ diagnostics

    def distances(self) -> dict:
        """Distances of the training rows for the diagnostic displays, in the scaled space:
        the score distances of the projected data (``sd_x``, with missing cells replaced by
        their fit) and of the fit (``sd_fit``), the distance of the data to their projection
        (``od_x``), of the data to their imputation (``d_imputed``) and of the imputation to
        the fit (``od_fit``), and the orthogonal distance of the standardized residuals
        (``od_std``)."""
        X = self._X_scaled
        V, mu = self.components_, self._center_scaled
        eigenvalues = self.explained_variance_
        if eigenvalues is None:
            eigenvalues = np.var(self.scores_, axis=0, ddof=1)
        fitted = self.fitted_ / self.scale_
        X_na = np.where(np.isnan(X), fitted, X)
        U_x = (X_na - mu) @ V
        imputed = self.X_imputed_ / self.scale_
        return {
            "sd_x": np.sqrt(np.sum(U_x**2 / eigenvalues, axis=1)),
            "sd_fit": np.sqrt(np.sum(self.scores_**2 / eigenvalues, axis=1)),
            "od_x": np.linalg.norm(X_na - mu - U_x @ V.T, axis=1),
            "d_imputed": np.sqrt(np.nansum((imputed - X) ** 2, axis=1)),
            "od_fit": np.linalg.norm(imputed - fitted, axis=1),
            "od_std": np.sqrt(np.nansum(self.standardized_residuals_**2, axis=1)),
        }

    def cellmap(self, figsize: tuple[int, int] = (7, 10), ax: Axes | None = None) -> Axes:
        """Residual cellmap of the training data: the standardized residuals, colored as in
        :meth:`robpy.outliers.DDC.cellmap`."""
        return plot_residual_cellmap(
            self.standardized_residuals_,
            columns=getattr(self, "feature_names_in_", None),
            figsize=figsize,
            ax=ax,
        )

    def enhanced_outlier_map(
        self, n_labels: int = 3, figsize: tuple[int, int] = (6, 5), ax: Axes | None = None
    ) -> Axes:
        """Enhanced outlier map (``enh.outliermap``): the norm of the standardized residuals
        of each row against its score distance, with their cutoffs. The color goes from
        white to black as the standardized total deviation goes from the first to the second
        row cutoff, and the size grows with the fraction of downweighted cells. The
        ``n_labels`` rows with the largest distances on each axis are labeled."""
        distances = self.distances()
        sd, od = distances["sd_x"], distances["od_std"]
        sd_cutoff = float(np.sqrt(chi2.ppf(self.quantile, self.n_components_)))
        od_cutoff = self._simulate_clean()["od_cutoff"]
        low, high = self.row_cutoffs_
        outlyingness = np.clip((self.rowwise_residuals_ - low) / (high - low), 0, 1)
        sizes = 15 + 60 * (1 - self.weights_cellwise_.mean(axis=1))
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        ax.scatter(
            sd,
            od,
            c=outlyingness,
            cmap=LinearSegmentedColormap.from_list("", ["white", "black"]),
            vmin=0,
            vmax=1,
            s=sizes,
            edgecolors="black",
        )
        ax.axvline(sd_cutoff, color="red", linestyle="--")
        ax.axhline(od_cutoff, color="red", linestyle="--")
        ax.set_xlabel("Score distance")
        ax.set_ylabel("Norm of the standardized residuals")
        ax.set_title("cellPCA outlier map")
        labeled = np.union1d(np.argsort(-sd)[:n_labels], np.argsort(-od)[:n_labels])
        for i in labeled if n_labels > 0 else []:
            ax.annotate(str(i), (sd[i], od[i]), fontsize=8)
        return ax

    def total_deviation_plot(
        self, figsize: tuple[int, int] = (8, 5), ax: Axes | None = None
    ) -> Axes:
        """Standardized total deviation of each training row against its index, with the
        first row cutoff."""
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        ax.scatter(np.arange(len(self.rowwise_residuals_)), self.rowwise_residuals_, s=16, c="k")
        ax.axhline(self.row_cutoffs_[0], color="red")
        ax.set_xlabel("index")
        ax.set_ylabel("standardized total deviation")
        return ax

    def drop_plot(self, figsize: tuple[int, int] = (9, 6), ax: Axes | None = None) -> Axes:
        """Drop plot: for each training row, its observed point (score distance, orthogonal
        distance of the data) linked to its imputed point (score distance of the fit,
        distance of the imputation to the fit), with their projections on the horizontal
        axis."""
        d = self.distances()
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        ax.vlines(d["sd_x"], 0, d["od_x"], color="purple", ls="--", lw=0.8)
        ax.vlines(d["sd_fit"], 0, d["od_fit"], color="orange", ls="--", lw=0.8)
        ax.plot(
            np.vstack([d["sd_x"], d["sd_fit"]]),
            np.vstack([d["od_x"], d["od_fit"]]),
            color="gray",
            lw=0.8,
        )
        ax.scatter(d["sd_x"], d["od_x"], color="purple", s=30, label="observed", zorder=3)
        ax.scatter(d["sd_fit"], d["od_fit"], color="orange", s=30, label="imputed", zorder=3)
        ax.axvline(np.sqrt(chi2.ppf(0.99, self.n_components_)), color="red")
        ax.set_xlabel("score distance")
        ax.set_ylabel("orthogonal distance")
        ax.legend(loc="upper left")
        return ax

    def functional_cellmap(
        self, rows, figsize: tuple[int, int] = (12, 6), ax: Axes | None = None
    ) -> Axes:
        """Standardized residuals of the given training rows as curves over the variables
        (for functional data), colored from yellow to red with their casewise outlyingness."""
        low, high = self.row_cutoffs_
        outlyingness = np.clip((self.rowwise_residuals_ - low) / (high - low), 0, 1)
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        cmap = plt.get_cmap("autumn_r")
        for i in np.atleast_1d(rows):
            ax.plot(self.standardized_residuals_[i], color=cmap(outlyingness[i]), lw=1)
        ax.axhline(0, color="gray", ls="--", lw=0.8)
        ax.set_xlabel("variables")
        ax.set_ylabel("standardized residual")
        return ax

    def silhouette_plot(self, figsize: tuple[int, int] = (8, 6), ax: Axes | None = None) -> Axes:
        """Sorted standardized total deviations of the training rows as horizontal bars, red
        beyond the first row cutoff."""
        values = np.sort(self.rowwise_residuals_)
        if ax is None:
            _, ax = plt.subplots(figsize=figsize)
        ax.barh(
            np.arange(values.size),
            values,
            color=np.where(values > self.row_cutoffs_[0], "#cc0000", "#4652a3"),
        )
        ax.axvline(self.row_cutoffs_[0], color="red")
        ax.set_xlabel("standardized total deviation")
        ax.set_ylabel("cases (sorted)")
        return ax


def _solve_stacked(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """pinv(A[i]) @ b[i] for each i (A of shape (m, k, k), b of shape (m, k))."""
    return (np.linalg.pinv(A) @ b[:, :, None])[:, :, 0]


class _FixedSubspace:
    """cellPCA with a fixed subspace: scores of (new) rows (``cellPCA_predict``)."""

    def __init__(
        self, V, mu, scale_1, scale_2, b_1, par, macropca, max_iter, mcd=None, aligned=True
    ):
        # aligned: start from the projection of the MacroPCA imputation on this subspace; else
        # from the MacroPCA scores, as the reference code (used while fitting, as there)
        self.aligned = aligned
        self.V, self.mu, self.scale_1, self.scale_2 = V, mu, scale_1, scale_2
        self.b_1, self.par, self.macropca, self.max_iter, self.mcd = (
            b_1,
            par,
            macropca,
            max_iter,
            mcd,
        )

    def scores(self, X: np.ndarray, tol: float) -> np.ndarray:
        return self.predict(X, tol)["U"]

    def predict(self, X: np.ndarray, tol: float, penalty: float = 0.0) -> dict:
        X = np.array(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        X[np.isinf(X)] = np.nan
        n, p = X.shape
        missing = np.isnan(X)
        M = (~missing).astype(float)
        if (M.sum(axis=1) == 0).any():
            raise ValueError("Rows without observed cells need to be removed first.")
        V, mu = self.V, self.mu
        k = V.shape[1]
        if self.macropca is not None:
            imputed = _macropca_impute(self.macropca, X)
            if self.aligned:
                U = (imputed - mu) @ V
            else:
                U = ((imputed - self.macropca.center) @ self.macropca.loadings)[:, :k]
        else:
            U = (np.where(missing, mu, X) - mu) @ V
        X = np.where(missing, U @ V.T, X)
        weights_c = weight_tanh((X - mu - U @ V.T) / self.scale_1, b=self.b_1) * M
        diff, iteration = np.inf, 1
        while diff > tol and iteration <= self.max_iter:
            U_old = U
            U = _solve_stacked(
                np.einsum("ji,nj,jl->nil", V, weights_c, V) + penalty * np.eye(k),
                (weights_c * (X - mu)) @ V,
            )
            diff = np.sqrt(np.sum((U - U_old) ** 2)) / (np.sqrt(np.sum(U_old**2)) + 1e-20)
            iteration += 1
            standardized = (X - mu - U @ V.T) / self.scale_1
            weights_c = weight_tanh(standardized, b=self.b_1) * M
        fitted = mu + U @ V.T
        rho = rho_tanh(standardized, b=self.b_1) * self.scale_1**2 * M
        rowti = np.sqrt(np.nansum(rho, axis=1) / M.sum(axis=1))
        weights_r = weight_tanh(rowti / self.scale_2, 1.5, *self.par)
        X_imputed = fitted + weights_c * (X - fitted)
        return {
            "U": U,
            "fitted": fitted,
            "X_imputed": X_imputed,
            "weights_c": weights_c,
            "weights_r": weights_r,
        }


# ---------------------------------------------------------------------------- choice of k


def _kneedle(x: np.ndarray, y: np.ndarray, sensitivity: float = 1.0) -> float | None:
    """Knee point of a curve by the kneedle algorithm (``kneedle`` in the reference code);
    None if there is none."""
    order = np.argsort(x, kind="stable")
    x0, y0 = np.asarray(x, dtype=float)[order], np.asarray(y, dtype=float)[order]
    xs = (x0 - x0.min()) / (x0.max() - x0.min())
    ys = (y0 - y0.min()) / (y0.max() - y0.min())
    decreasing = y0[-1] - y0[0] < 0
    differ = np.abs(ys - (1 - xs)) if decreasing else np.abs(ys - xs)
    # findPeaks(differ) - 1, as 0-based indices
    peaks = np.flatnonzero(np.diff(np.sign(np.diff(differ))) < 0) + 1
    threshold_margin = sensitivity * np.mean(np.diff(xs))
    for i, peak in enumerate(peaks):
        # the R loop runs from this peak to the next one (or the end), both included
        end = peaks[i + 1] if i + 2 < len(peaks) else len(differ) - 1
        if np.any(differ[peak : end + 1] < differ[peak] - threshold_margin):
            return float((x0.max() - x0.min()) * xs[peak] + x0.min())
    return None


def select_k(
    X: np.ndarray | pd.DataFrame,
    k_values=None,
    selection: str = "kneedle",
    fev: float = 0.9,
    b_1: float = 1.5,
    max_iter: int = 100,
    random_state: int | None = 0,
) -> dict:
    """Choose the number of components of cellPCA (``select_k`` of the reference code).

    cellPCA is fitted for each candidate k, and its objective (the robust residual
    variability) is compared with that of the coordinatewise median (k = 0). With
    ``selection="kneedle"``, k is the knee point of the objectives as a function of k; with
    ``selection="fev"``, the smallest k whose fraction of explained variability (1 minus the
    ratio of the objectives) exceeds ``fev``.

    Args:
        X (np.ndarray | pd.DataFrame): Data, may contain missing values.
        k_values (list[int] | None, optional): Candidate numbers of components. Defaults to
            1, ..., min(10, p - 1).
        selection (str, optional): "kneedle" or "fev". Defaults to "kneedle".
        fev (float, optional): Fraction of explained variability for ``selection="fev"``.
            Defaults to 0.9.
        b_1 (float, optional): Tuning constant of the cellwise rho function. Defaults to 1.5.
        max_iter (int, optional): Maximum number of iterations of each fit. Defaults to 100,
            as in the reference code.
        random_state (int | None, optional): Seed of the MCD of the scores.

    Returns:
        dict: The chosen ``k`` (None if no knee is found or the fraction is never reached),
        the candidates ``k_values``, the ``objectives`` (for k = 0 and each candidate), the
        ``explained`` fractions and the fitted ``models``.
    """
    X = np.array(X.to_numpy() if isinstance(X, pd.DataFrame) else X, dtype=float)
    n, p = X.shape
    k_values = list(range(1, min(10, p - 1) + 1)) if k_values is None else list(k_values)
    models = [
        CellPCA(k, b_1=b_1, max_iter=max_iter, random_state=random_state).fit(X) if k != p else None
        for k in k_values
    ]
    objectives = [
        cellpca_objective(X, np.tile(np.nanmedian(X, axis=0), (n, 1)), b_1, rho2_parameters(p))
    ]
    objectives += [
        cellpca_objective(X, m.fitted_, b_1, m.rho2_par_) if m is not None else 0.0 for m in models
    ]
    objectives = np.array(objectives)
    explained = 1 - objectives[1:] / objectives[0]
    if selection == "fev":
        above = np.flatnonzero(explained > fev)
        k = k_values[above[0]] if above.size > 0 else None
    elif selection == "kneedle":
        knee = _kneedle(np.arange(len(k_values) + 1), np.sort(objectives)[::-1])
        k = None if knee is None or knee < 1 else k_values[int(round(knee)) - 1]
    else:
        raise ValueError('selection must be "kneedle" or "fev".')
    return {
        "k": k,
        "k_values": k_values,
        "objectives": objectives,
        "explained": explained,
        "models": models,
    }
