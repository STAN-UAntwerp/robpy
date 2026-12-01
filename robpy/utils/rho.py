import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.stats import norm


class BaseRho:
    """
    Base class for robust loss functions.
    """

    def rho(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def psi(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError


class TukeyBisquare(BaseRho):
    def __init__(self, c: float = 1.56):
        """
        Tukey's bisquare loss function.

        Args:
            c (float, optional):
                Tuning constant controlling the cutoff. Defaults to 1.56.
        """
        self.c = c

    def rho(self, X: np.ndarray) -> np.ndarray:
        return np.where(
            np.abs(X) <= self.c,
            (X**2 / 2) - (X**4 / (2 * self.c**2)) + (X**6 / (6 * self.c**4)),
            self.c**2 / 6,
        )

    def psi(self, X: np.ndarray) -> np.ndarray:
        return np.where(np.abs(X) <= self.c, X * (1 - (X / self.c) ** 2) ** 2, 0)


class Huber(BaseRho):
    def __init__(self, b: float = 1.5):
        """
        Huber's loss function.

        Args:
            b (float, optional):
                Threshold between the quadratic and linear regions of loss. Defaults to 1.5.
        """
        self.b = b

    def rho(self, X: np.ndarray) -> np.ndarray:
        return np.where(np.abs(X) <= self.b, X**2 / 2, self.b * np.abs(X) - self.b**2 / 2)

    def psi(self, X: np.ndarray) -> np.ndarray:
        return np.where(np.abs(X) <= self.b, X, self.b * np.sign(X))


# ---------------------------------------------------------------------------- tanh (wrapping)


def _logcosh(x: np.ndarray) -> np.ndarray:
    a = np.abs(x)
    return a + np.log1p(np.exp(-2.0 * a)) - np.log(2.0)


def rho_tanh(
    x: np.ndarray,
    b: float = 1.5,
    bb: float = 1.5,
    cc: float = 4.0,
    q1: float = 1.540793,
    q2: float = 0.8622731,
) -> np.ndarray:
    """Rho function of the hyperbolic tangent (wrapping) estimator, as ``rho_tanh_cpp_vec``:
    quadratic up to bb, constant from cc on, with x rescaled by 1.5 / b."""
    xx = (1.5 / b) * np.asarray(x, dtype=float)
    dd = bb**2 / 2 + (q1 / q2) * _logcosh(q2 * (cc - bb))
    a = np.abs(xx)
    with np.errstate(invalid="ignore"):
        out = dd - (q1 / q2) * _logcosh(q2 * (cc - a))
        out = np.where(a <= bb, 0.5 * xx**2, out)
        out = np.where(a >= cc, dd, out)
    return out


def weight_tanh(
    x: np.ndarray,
    b: float = 1.5,
    bb: float = 1.5,
    cc: float = 4.0,
    q1: float = 1.540793,
    q2: float = 0.8622731,
) -> np.ndarray:
    """Weight function psi(x) / x of the hyperbolic tangent estimator, as
    ``weight_tanh_cpp_vec`` (nan for non-finite input)."""
    xx = (1.5 / b) * np.asarray(x, dtype=float)
    a = np.abs(xx)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = q1 * np.tanh(q2 * (cc - a)) / a
        out = np.where(a <= bb, 1.0, out)
        out = np.where(a >= cc, 0.0, out)
    return np.where(np.isfinite(xx), out, np.nan)


def _psi_wrap(x, b, c, A, B, k):
    a = np.abs(x)
    out = np.where(
        (a >= b) & (a <= c),
        np.sqrt(A * (k - 1)) * np.tanh(0.5 * np.sqrt((k - 1) * B**2 / A) * (c - a)) * np.sign(x),
        x,
    )
    return np.where(a >= c, 0.0, out)


def calculate_q1q2(b: float, c: float, maxit: int = 500, prec: float = 1e-10) -> tuple:
    """Constants q1, q2 that make the wrapping psi function with corner b and rejection point c
    continuous (``calculateq1q2``)."""
    A = 2 * norm.cdf(c) - 1 - 2 * c * norm.pdf(c)
    B = 2 * norm.cdf(c) - 1
    k = max(1.0, c)
    A_new, B_new, k_new = A, B, k
    for _ in range(maxit):
        A, B, k = A_new, B_new, k_new
        k_new = minimize_scalar(
            lambda y: abs(
                b - np.sqrt(A * (y - 1)) * np.tanh(0.5 * np.sqrt((y - 1) * B**2 / A) * (c - b))
            ),
            bounds=(1 + prec, 1000),
            method="bounded",
            options={"xatol": prec},
        ).x
        A_new = quad(lambda y: _psi_wrap(y, b, c, A, B, k) ** 2 * norm.pdf(y), -c, c)[0]
        B_new = quad(lambda y: abs(_psi_wrap(y, b, c, A, B, k)) * abs(y) * norm.pdf(y), -c, c)[0]
        if max(abs(A_new - A), abs(B_new - B), abs(k_new - k)) < prec:
            break
    q1 = np.sqrt(A_new * (k_new - 1))
    q2 = B_new / 2 * np.sqrt((k_new - 1) / A_new)
    return q1, q2


class TanhWrapping(BaseRho):
    def __init__(
        self,
        b: float = 1.5,
        bb: float | None = None,
        cc: float | None = None,
        q1: float | None = None,
        q2: float | None = None,
    ):
        """
        Hyperbolic tangent (wrapping) loss function of the cellPCA, cellRCov and cellMR
        estimators, as ``rho_tanh`` and ``weight_tanh`` in the R code of Centofanti, Hubert &
        Rousseeuw. Its psi function is the identity up to the corner point ``bb``, decreases to 0
        by a hyperbolic tangent between ``bb`` and the rejection point ``cc``, and is 0 beyond
        ``cc``.

        Two parametrizations:

        - by default (``bb`` and ``cc`` None), the cellwise loss rho_1: ``bb = 1.5``,
          ``cc = 4``, ``q1 = 1.540793``, ``q2 = 0.8622731``, applied to ``1.5 * x / b``;
        - with ``bb`` and ``cc`` (and ``b`` ignored), for instance the casewise loss rho_2; the
          constants ``q1`` and ``q2`` that make psi continuous are computed by
          :func:`calculate_q1q2` when they are not given. With ``bb > 100`` the loss is
          quadratic (``x**2``, weight 1), as in the R code.

        Args:
            b (float, optional): Tuning constant of the default parametrization. Defaults to 1.5.
            bb (float | None, optional): Corner point.
            cc (float | None, optional): Rejection point.
            q1 (float | None, optional): Constant of the hyperbolic tangent part.
            q2 (float | None, optional): Constant of the hyperbolic tangent part.

        References:
            - Raymaekers, J., & Rousseeuw, P. J. (2021). Fast robust correlation for
              high-dimensional data. Technometrics, 63(2), 184-198.
            - Centofanti, F., Hubert, M., Raymaekers, J., & Rousseeuw, P. J. (2025). Robust
              principal components by casewise and cellwise weighting. Journal of the American
              Statistical Association.
        """
        self.b = b
        self.bb = bb
        self.cc = cc
        self.q1 = q1
        self.q2 = q2
        self._quadratic = bb is not None and cc is not None and bb > 100
        if bb is None or cc is None:
            self._params = (b, 1.5, 4.0, 1.540793, 0.8622731)
        elif not self._quadratic:
            if q1 is None or q2 is None:
                q1, q2 = calculate_q1q2(bb, cc)
            self._params = (1.5, bb, cc, q1, q2)

    def rho(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self._quadratic:
            return X**2
        return rho_tanh(X, *self._params)

    def weight(self, X: np.ndarray) -> np.ndarray:
        """psi(x) / x (1 at 0, nan for missing values)."""
        X = np.asarray(X, dtype=float)
        if self._quadratic:
            return np.where(np.isnan(X), np.nan, 1.0)
        out = weight_tanh(X, *self._params)
        return np.where(X == 0, 1.0, out)

    def psi(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return self.weight(X) * X
