"""Sequential Monte Carlo confidence for a frozen dataset, not population uncertainty.

Waudby-Smith & Ramdas (2024), JRSS B 86(1), 1–27, doi:10.1093/jrsssb/qkad009.
Implementation follows PrPl-EB, Theorem 2, equations 13–15 in arXiv v7:
https://arxiv.org/html/2010.09686v7#S3.SS2
Use X=(r+1)/2 in [0,1], c=1/2, regularized predictors and running intersection.
The theorem requires a constant conditional mean; independently sampled splits
of fixed answers satisfy it. Adaptive stopping is allowed, adaptive buyer-data
collection is not covered. alpha is this stream's allocated error budget.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class PrPlEB:
    """Batched independent streams; O(streams * batch) memory, no stored history.

    Defaults follow eq.15: mu_0=.5, sigma_0²=.25 and lambda cap=.5.
    Regularized variance for the NEXT bet uses residuals to mu_i; the bound's
    variance process uses residuals to mu_{i-1}. These are deliberately different.
    """

    def __init__(self, alpha: float, streams: int = 1) -> None:
        if not 0 < alpha < 1 or streams < 1:
            raise ValueError("alpha must be in (0,1); streams must be positive")
        self.alpha = alpha
        self.n = 0
        self.sum_x = np.zeros(streams)
        self.residual_sum = np.zeros(streams)
        self.sum_lambda = np.zeros(streams)
        self.sum_lambda_x = np.zeros(streams)
        self.penalty = np.zeros(streams)
        self.lo = np.zeros(streams)
        self.hi = np.ones(streams)

    def feed(self, raw_correlations: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Return running lower/upper bounds and unweighted raw-r sample means."""
        r = np.asarray(raw_correlations, dtype=float)
        if r.ndim != 2 or r.shape[0] != len(self.sum_x) or not r.shape[1]:
            raise ValueError("expected nonempty (streams, observations) array")
        if not np.all(np.isfinite(r)) or np.any(abs(r) > 1):
            raise ValueError("correlations must be finite in [-1,1]; count undefined separately")
        x = (r + 1) / 2
        t = self.n + np.arange(1, x.shape[1] + 1)
        sx = self.sum_x[:, None] + np.cumsum(x, axis=1)
        mu = (0.5 + sx) / (t + 1)
        previous_mu = (0.5 + sx - x) / t
        residuals = (x - mu) ** 2
        sr = self.residual_sum[:, None] + np.cumsum(residuals, axis=1)
        previous_variance = (0.25 + sr - residuals) / t
        log_alpha = math.log(2 / self.alpha)
        lam = np.minimum(0.5, np.sqrt(2 * log_alpha / (previous_variance * t * np.log1p(t))))
        sl = self.sum_lambda[:, None] + np.cumsum(lam, axis=1)
        slx = self.sum_lambda_x[:, None] + np.cumsum(lam * x, axis=1)
        penalty = self.penalty[:, None] + np.cumsum(
            (x - previous_mu) ** 2 * (-np.log1p(-lam) - lam), axis=1
        )
        radius = (log_alpha + penalty) / sl
        lo = np.maximum.accumulate(np.maximum(self.lo[:, None], slx / sl - radius), axis=1)
        hi = np.minimum.accumulate(np.minimum(self.hi[:, None], slx / sl + radius), axis=1)
        self.n += x.shape[1]
        self.sum_x, self.residual_sum = sx[:, -1].copy(), sr[:, -1].copy()
        self.sum_lambda, self.sum_lambda_x = sl[:, -1].copy(), slx[:, -1].copy()
        self.penalty, self.lo, self.hi = penalty[:, -1].copy(), lo[:, -1].copy(), hi[:, -1].copy()
        return 2 * lo - 1, 2 * hi - 1, 2 * sx / t - 1
