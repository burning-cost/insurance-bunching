"""
MultiThresholdScanner — test all rating thresholds simultaneously.

The multiple testing problem is real here. If you test 20 sum-insured
bands, you expect one false positive at 5% significance by chance.
Benjamini-Hochberg FDR (Benjamini & Hochberg 1995) is the right
correction for this context: it controls the expected proportion of
false discoveries rather than the family-wise error rate. For
regulatory evidence, FDR is more defensible than Bonferroni because
you're not claiming to have found NO false positives — you're
controlling how many you expect.

Returns a polars DataFrame for easy downstream filtering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
import polars as pl

from insurance_bunching.estimator import BunchingEstimator, BunchingResult


@dataclass
class ThresholdResult:
    """Result for a single threshold in a multi-threshold scan."""

    threshold: float
    B: float
    B_se: float
    B_ci: tuple[float, float]
    p_value: float
    p_adjusted: float  # BH-adjusted
    significant: bool  # at FDR level
    n_obs_in_window: int
    result: BunchingResult


class MultiThresholdScanner:
    """
    Scan multiple thresholds for bunching and apply BH FDR correction.

    Parameters
    ----------
    z : array-like
        Running variable (shared across all thresholds).
    thresholds : list of float
        Thresholds to test. All are tested with the same estimator settings.
    weights : array-like or None
        Exposure weights.
    fdr_level : float
        FDR control level. Default 0.05.
    binwidth : float or None
        Bin width. Auto if None.
    poly_degree : int
        Polynomial degree. Default 9.
    excl_left : int
        Exclusion window left bins. Default 2.
    excl_right : int
        Exclusion window right bins. Default 2.
    round_numbers : list of float or None
        Round-number fixed effects.
    n_boot : int
        Bootstrap replications per threshold. Default 200.
    notch : bool
        Notch vs kink mode. Default False.
    seed : int or None
        Random seed (same for all thresholds).

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_bunching import MultiThresholdScanner
    >>> rng = np.random.default_rng(42)
    >>> z = np.concatenate([rng.normal(5000, 800, 9500), [5000] * 500])
    >>> scanner = MultiThresholdScanner(
    ...     z, thresholds=[3000, 5000, 7000], n_boot=50, seed=42
    ... )
    >>> summary = scanner.scan()
    >>> assert "threshold" in summary.columns
    """

    def __init__(
        self,
        z: npt.ArrayLike,
        thresholds: list[float],
        weights: Optional[npt.ArrayLike] = None,
        fdr_level: float = 0.05,
        binwidth: Optional[float] = None,
        poly_degree: int = 9,
        excl_left: int = 2,
        excl_right: int = 2,
        round_numbers: Optional[list[float]] = None,
        n_boot: int = 200,
        notch: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        self.z = np.asarray(z, dtype=float)
        self.thresholds = sorted(thresholds)
        self.weights = np.asarray(weights, dtype=float) if weights is not None else None
        self.fdr_level = fdr_level
        self.binwidth = binwidth
        self.poly_degree = poly_degree
        self.excl_left = excl_left
        self.excl_right = excl_right
        self.round_numbers = round_numbers
        self.n_boot = n_boot
        self.notch = notch
        self.seed = seed
        self._results: list[ThresholdResult] = []

    @staticmethod
    def benjamini_hochberg(p_values: np.ndarray, alpha: float = 0.05) -> np.ndarray:
        """
        Apply Benjamini-Hochberg FDR correction.

        Parameters
        ----------
        p_values : array of p-values
        alpha : FDR level

        Returns
        -------
        p_adjusted : BH-adjusted p-values (Storey-style, values are
            comparable to the original alpha threshold).
        """
        n = len(p_values)
        if n == 0:
            return np.array([])

        # Sort p-values
        order = np.argsort(p_values)
        p_sorted = p_values[order]

        # BH adjusted p-values
        p_adj = np.minimum(1.0, p_sorted * n / (np.arange(1, n + 1)))
        # Enforce monotonicity (cumulative min from right)
        for i in range(n - 2, -1, -1):
            p_adj[i] = min(p_adj[i], p_adj[i + 1])

        # Unsort
        p_adj_unsorted = np.empty(n)
        p_adj_unsorted[order] = p_adj
        return p_adj_unsorted

    def scan(self) -> pl.DataFrame:
        """
        Run bunching estimation at each threshold and apply BH correction.

        Returns
        -------
        pl.DataFrame
            Sorted by p_value ascending, columns:
            threshold, B, B_se, B_ci_lower, B_ci_upper, p_value,
            p_adjusted, significant, n_obs_in_window.
        """
        raw_results: list[dict] = []
        br_list: list[BunchingResult] = []
        threshold_results: list[ThresholdResult] = []

        for thr in self.thresholds:
            est = BunchingEstimator(
                z=self.z,
                threshold=thr,
                weights=self.weights,
                binwidth=self.binwidth,
                poly_degree=self.poly_degree,
                excl_left=self.excl_left,
                excl_right=self.excl_right,
                round_numbers=self.round_numbers,
                n_boot=self.n_boot,
                notch=self.notch,
                seed=self.seed,
            )
            result = est.fit()
            br_list.append(result)

            # Count observations in exclusion window
            excl_df = result.counterfactual[result.counterfactual["in_exclusion_window"]]
            n_in_window = int(excl_df["observed"].sum())

            raw_results.append({
                "threshold": thr,
                "B": result.B,
                "B_se": result.B_se,
                "B_ci_lower": result.B_ci[0],
                "B_ci_upper": result.B_ci[1],
                "p_value": result.p_value,
                "n_obs_in_window": n_in_window,
            })

        # BH correction
        p_values = np.array([r["p_value"] for r in raw_results])
        p_adjusted = self.benjamini_hochberg(p_values, alpha=self.fdr_level)

        for i, (r, br) in enumerate(zip(raw_results, br_list)):
            r["p_adjusted"] = float(p_adjusted[i])
            r["significant"] = bool(p_adjusted[i] < self.fdr_level)
            tr = ThresholdResult(
                threshold=r["threshold"],
                B=r["B"],
                B_se=r["B_se"],
                B_ci=(r["B_ci_lower"], r["B_ci_upper"]),
                p_value=r["p_value"],
                p_adjusted=r["p_adjusted"],
                significant=r["significant"],
                n_obs_in_window=r["n_obs_in_window"],
                result=br,
            )
            threshold_results.append(tr)

        self._results = threshold_results

        df = pl.DataFrame(raw_results).with_columns(
            pl.Series("p_adjusted", p_adjusted),
            pl.Series("significant", p_adjusted < self.fdr_level),
        ).sort("p_value")

        return df

    @property
    def results(self) -> list[ThresholdResult]:
        """List of ThresholdResult objects after scan()."""
        return self._results

    def significant_thresholds(self) -> list[float]:
        """Return thresholds significant after BH FDR correction."""
        return [r.threshold for r in self._results if r.significant]
