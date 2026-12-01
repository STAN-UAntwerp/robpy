from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from abc import abstractmethod
from matplotlib.axes import Axes
from sklearn.decomposition._base import _BasePCA
from scipy.stats import chi2, norm
from robpy.outliers.ddc import get_custom_cmap
from robpy.univariate import UnivariateMCD


class RobustPCA(_BasePCA):
    def __init__(self, *, n_components: int | None = None):
        """Base class for robust PCA estimators.

        Args:
            n_components (int | None, optional):
                Number of components to select. If None, it is set during fit.

        """
        self.n_components = n_components

    @abstractmethod
    def fit(self, X: np.ndarray):
        """Fit the robust PCA model to the data.

        Args:
            X (np.ndarray): Data to fit the model to.
        """
        pass

    @property
    def _column_scales(self) -> np.ndarray | float:
        """Scales by which the columns were divided before the PCA (1: no scaling).
        Estimators that scale the columns override this, so that ``transform`` and ``project``
        take data on the original scale."""
        return 1.0

    @staticmethod
    def _prepare_input(X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """X as a float array (DataFrames are accepted)."""
        return np.asarray(X.to_numpy() if isinstance(X, pd.DataFrame) else X, dtype=float)

    def transform(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Apply dimensionality reduction to X: project it on the principal components
        extracted from the training data.

        Args:
            X (np.ndarray | pd.DataFrame): New data of shape (n_samples, n_features), on the
                original scale of the training data.

        Returns:
            np.ndarray: Scores of shape (n_samples, n_components).
        """
        X = self._prepare_input(X)
        if self.location_ is None:
            self.location_ = np.mean(X, axis=0)
        return ((X - self.location_) / self._column_scales) @ self.components_

    def project(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Project the data onto the subspace spanned by the principal components.

        Args:
            X (np.ndarray | pd.DataFrame): Data to project, on the original scale.

        Returns:
            np.ndarray: The projection of the centered data on the subspace, on the original
            scale (add ``location_`` for the fit of X itself).
        """
        return (self.transform(X) @ self.components_.T) * self._column_scales

    def plot_outlier_map(
        self,
        X: np.ndarray | pd.DataFrame,
        figsize: tuple[int, int] = (4, 4),
        return_distances: bool = False,
    ) -> None | tuple[np.ndarray, np.ndarray, float, float]:
        """Plot orthogonal distances versus score distances to identify different types of
        outliers.

        The score distance (SD) measures how far a case lies from the center within the PCA
        subspace, the orthogonal distance (OD) how far it lies from the subspace. Cases beyond
        the SD cutoff only are good leverage points, cases beyond the OD cutoff only are
        orthogonal outliers, and cases beyond both are bad leverage points.

        Args:
            X (np.ndarray | pd.DataFrame): Data matrix (n x p).
            figsize (tuple[int, int], optional): Size of the plot. Defaults to (4, 4).
            return_distances (bool, optional):
                Whether to return the distances and cutoff values. Defaults to False.

        Returns:
            None | tuple: With ``return_distances``, the score distances, orthogonal distances,
            score distance cutoff and orthogonal distance cutoff.
        """
        X = self._prepare_input(X)
        if getattr(self, "explained_variance_", None) is None:
            raise ValueError("The outlier map needs explained_variance_, which this model lacks.")
        # distances on the scale of the PCA (of the scaled columns, if they are scaled)
        orthogonal_distances = np.linalg.norm(
            ((X - self.location_) - self.project(X)) / self._column_scales, axis=1
        )
        score_distances = np.sqrt(
            np.sum(np.square(self.transform(X)) / self.explained_variance_, axis=1)
        )
        _, ax = plt.subplots(1, 1, figsize=figsize)
        ax.scatter(score_distances, orthogonal_distances)
        ax.set_xlabel("Score distance")
        ax.set_ylabel("Orthogonal distance")
        n_components = getattr(self, "n_components_", None) or self.n_components
        score_cutoff = np.sqrt(float(chi2.ppf(0.975, n_components)))
        od_cutoff = get_od_cutoff(orthogonal_distances)
        ax.axvline(score_cutoff, color="r", linestyle="--")
        ax.axhline(od_cutoff, color="r", linestyle="--")
        if return_distances:
            return (score_distances, orthogonal_distances, score_cutoff, od_cutoff)


def get_od_cutoff(orthogonal_distances: np.ndarray) -> float:
    mcd = UnivariateMCD().fit(orthogonal_distances ** (2 / 3))
    return float(mcd.location + mcd.scale * norm.ppf(0.975)) ** (3 / 2)


def plot_residual_cellmap(
    standardized_residuals: np.ndarray,
    columns: list | None = None,
    rows: list | None = None,
    vmax_clip: float = float(np.sqrt(chi2.ppf(0.999, df=1))),
    figsize: tuple[int, int] = (7, 10),
    ax: Axes | None = None,
) -> Axes:
    """Residual cellmap: a heatmap of standardized cellwise residuals, with the colors of
    :meth:`robpy.outliers.DDC.cellmap` (blue for negative and red for positive outlying
    residuals, clipped at ``vmax_clip``; missing cells blank).

    Args:
        standardized_residuals (np.ndarray): Array of shape (n_samples, n_features).
        columns (list | None, optional): Column labels.
        rows (list | None, optional): Row labels.
        vmax_clip (float, optional): Absolute residual with the darkest color.
        figsize (tuple[int, int], optional): Figure size when ``ax`` is None.
        ax (Axes | None, optional): Axes to draw on.

    Returns:
        Axes: The axes with the heatmap.
    """
    frame = pd.DataFrame(standardized_residuals, index=rows, columns=columns)
    if ax is None:
        _, ax = plt.subplots(1, 1, figsize=figsize)
    return sns.heatmap(
        frame,
        cmap=get_custom_cmap(vmax_clip),
        cbar_kws={"label": "Standardized residuals"},
        ax=ax,
        vmin=-vmax_clip,
        vmax=vmax_clip,
        linewidths=1 / len(frame) * figsize[1] * 0.1,
        linecolor="white",
    )
