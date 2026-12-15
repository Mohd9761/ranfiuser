"""The digital twin: per-user behavioural baseline and deviation scoring.

This is the component the framework is named for, and it is what distinguishes
the approach from a population-level window classifier. The twin holds, for each
monitored user, a statistical model of that user's normal windowed behaviour.
At inference it emits a deviation score expressing how atypical the current
window is *for that specific user*, which is appended to the feature vector so
the detector reasons about departure-from-own-baseline rather than about
absolute feature values.

Fitting discipline: a baseline is estimated ONLY from training-partition windows
labelled benign for that user. Test windows never contribute to any baseline, so
no evaluation window informs the reference it is scored against.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional

EPS = 1e-9


@dataclass
class UserBaseline:
    """Statistical reference for one user's benign windowed behaviour."""
    user: str
    mean: np.ndarray
    std: np.ndarray
    # robust location/scale, used for the per-feature z-style deviation
    median: np.ndarray
    iqr: np.ndarray
    # diagonal-covariance log-likelihood normaliser
    n: int = 0
    # per-user alert threshold, calibrated as a high quantile of the training
    # deviation distribution (so "unusual for this user" is user-relative)
    threshold: float = float("nan")

    def deviation(self, X: np.ndarray) -> np.ndarray:
        """Per-window scalar deviation from this user's baseline.

        Diagonal Mahalanobis distance (mean/std standardised L2), which is the
        natural scalar summary when the baseline is a per-feature Gaussian.
        """
        z = (X - self.mean) / (self.std + EPS)
        return np.sqrt(np.sum(z * z, axis=1) / max(X.shape[1], 1))

    def robust_deviation(self, X: np.ndarray) -> np.ndarray:
        """Median/IQR variant, resistant to heavy tails in benign behaviour."""
        z = (X - self.median) / (self.iqr + EPS)
        return np.sqrt(np.sum(z * z, axis=1) / max(X.shape[1], 1))

    def neg_loglik(self, X: np.ndarray) -> np.ndarray:
        """Negative log-likelihood under a diagonal Gaussian baseline."""
        var = (self.std ** 2) + EPS
        ll = -0.5 * (np.log(2 * np.pi * var) + ((X - self.mean) ** 2) / var)
        return -ll.sum(axis=1)


class DigitalTwin:
    """Holds one UserBaseline per monitored user, plus a population fallback."""

    def __init__(self, threshold_quantile: float = 0.999):
        self.baselines: Dict[str, UserBaseline] = {}
        self.population: Optional[UserBaseline] = None
        self.threshold_quantile = threshold_quantile

    # ---- fitting ---------------------------------------------------------
    def fit(self, X: np.ndarray, users: np.ndarray, benign_mask: np.ndarray):
        """Estimate a baseline per user from that user's BENIGN training windows."""
        def _mk(user, Xu):
            mean = Xu.mean(axis=0)
            std = Xu.std(axis=0)
            med = np.median(Xu, axis=0)
            q75, q25 = np.percentile(Xu, [75, 25], axis=0)
            b = UserBaseline(user=user, mean=mean, std=std, median=med,
                             iqr=(q75 - q25), n=len(Xu))
            d = b.deviation(Xu)
            b.threshold = float(np.quantile(d, self.threshold_quantile))
            return b

        Xb, ub = X[benign_mask], users[benign_mask]
        if len(Xb):
            self.population = _mk("__population__", Xb)
        for u in np.unique(ub):
            Xu = Xb[ub == u]
            if len(Xu) >= 50:            # enough to estimate a baseline
                self.baselines[u] = _mk(u, Xu)
        return self

    # ---- inference -------------------------------------------------------
    def _for(self, user: str) -> UserBaseline:
        return self.baselines.get(user) or self.population

    def deviation_features(self, X: np.ndarray, users: np.ndarray) -> np.ndarray:
        """Per-window twin features, appended to the behavioural feature vector.

        Columns:
          0  mahalanobis deviation from the user's own baseline
          1  robust (median/IQR) deviation from the user's own baseline
          2  negative log-likelihood under the user's baseline
          3  deviation expressed relative to the user's calibrated threshold
          4  excess over the user's threshold (0 when within normal range)
        """
        out = np.zeros((len(X), 5), dtype=np.float64)
        for u in np.unique(users):
            m = users == u
            b = self._for(u)
            if b is None:
                continue
            d = b.deviation(X[m])
            rd = b.robust_deviation(X[m])
            nll = b.neg_loglik(X[m])
            thr = b.threshold if np.isfinite(b.threshold) and b.threshold > 0 else 1.0
            out[m, 0] = d
            out[m, 1] = rd
            out[m, 2] = nll
            out[m, 3] = d / thr
            out[m, 4] = np.maximum(0.0, d - thr)
        # compress heavy tails; these are ratios/distances spanning decades
        out = np.sign(out) * np.log1p(np.abs(out))
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


TWIN_FEATURE_NAMES = [
    "twin_deviation", "twin_robust_deviation", "twin_neg_loglik",
    "twin_deviation_ratio", "twin_threshold_excess",
]
