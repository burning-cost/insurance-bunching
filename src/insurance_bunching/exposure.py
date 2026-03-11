"""
ExposureWeightedBunching — insurance-idiomatic wrapper around BunchingEstimator.

The main difference from calling BunchingEstimator directly is that this
class takes a DataFrame with named columns, handles the exposure weight
extraction, and provides insurance-friendly defaults and validation.

Why a separate class? Insurance analysts work with DataFrames, not raw
arrays. The column-name interface reduces transcription errors and makes
the intent clear in code review ("exposure_col='earned_years'" is more
readable than passing the 13th column).
"""

from __future__ import annotations

from typing import Optional, Literal, Union
import warnings

import numpy as np
import pandas as pd
import matplotlib.figure

from insurance_bunching.estimator import BunchingEstimator, BunchingResult


class ExposureWeightedBunching:
    """
    Insurance-idiomatic bunching estimator.

    Takes a DataFrame with named columns for the running variable and
    exposure. Delegates all estimation to BunchingEstimator.

    Parameters
    ----------
    data : pd.DataFrame
        Policy or claim data. One row per policy (or aggregated with exposure).
    running_var : str
        Column name for the running variable (e.g., 'sum_insured', 'mileage').
    exposure_col : str or None
        Column name for exposure weights (e.g., 'earned_years'). If None,
        each row is treated as one unit of exposure.
    threshold : float
        The pricing threshold z* to test.
    threshold_type : 'kink' or 'notch'
        'kink': slope change in the pricing function (most common).
        'notch': discrete jump in price (e.g., sum-insured band boundary).
    binwidth : float or None
        Bin width. Auto-estimated if None.
    poly_degree : int
        Polynomial degree for counterfactual. Default 9.
    excl_left : int
        Bins to exclude left of z*. Default 2.
    excl_right : int
        Bins to exclude right of z*. Default 2.
    round_numbers : list of float or None
        Round numbers to control for.
    n_boot : int
        Bootstrap replications. Default 200.
    t0 : float or None
        Pre-threshold marginal rate (for elasticity).
    t1 : float or None
        Post-threshold marginal rate (for elasticity).
    seed : int or None
        Random seed.

    Examples
    --------
    >>> import pandas as pd
    >>> import numpy as np
    >>> rng = np.random.default_rng(1)
    >>> df = pd.DataFrame({
    ...     'sum_insured': np.concatenate([
    ...         rng.normal(50_000, 10_000, 9000),
    ...         [50_000] * 1000,
    ...     ]),
    ...     'earned_years': rng.uniform(0.5, 1.0, 10_000),
    ... })
    >>> ewb = ExposureWeightedBunching(
    ...     df, running_var='sum_insured',
    ...     exposure_col='earned_years', threshold=50_000,
    ... )
    >>> result = ewb.fit()
    """

    def __init__(
        self,
        data: pd.DataFrame,
        running_var: str,
        threshold: float,
        exposure_col: Optional[str] = None,
        threshold_type: Literal["kink", "notch"] = "kink",
        binwidth: Optional[float] = None,
        poly_degree: int = 9,
        excl_left: int = 2,
        excl_right: int = 2,
        round_numbers: Optional[list[float]] = None,
        n_boot: int = 200,
        t0: Optional[float] = None,
        t1: Optional[float] = None,
        seed: Optional[int] = None,
    ) -> None:
        if running_var not in data.columns:
            raise ValueError(f"running_var '{running_var}' not found in DataFrame columns.")
        if exposure_col is not None and exposure_col not in data.columns:
            raise ValueError(f"exposure_col '{exposure_col}' not found in DataFrame columns.")

        self.data = data
        self.running_var = running_var
        self.exposure_col = exposure_col
        self.threshold = threshold
        self.threshold_type = threshold_type
        self._estimator_kwargs = dict(
            binwidth=binwidth,
            poly_degree=poly_degree,
            excl_left=excl_left,
            excl_right=excl_right,
            round_numbers=round_numbers,
            n_boot=n_boot,
            notch=(threshold_type == "notch"),
            t0=t0,
            t1=t1,
            seed=seed,
        )
        self._estimator: Optional[BunchingEstimator] = None
        self._result: Optional[BunchingResult] = None

    def _prepare_data(self) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Extract z and weights arrays, dropping nulls."""
        z_series = self.data[self.running_var].dropna()
        if self.exposure_col is not None:
            combined = self.data[[self.running_var, self.exposure_col]].dropna()
            z = combined[self.running_var].to_numpy(dtype=float)
            weights = combined[self.exposure_col].to_numpy(dtype=float)
            if np.any(weights <= 0):
                warnings.warn(
                    f"Some exposure weights in '{self.exposure_col}' are <= 0. "
                    "These will distort the counterfactual fit.",
                    UserWarning,
                    stacklevel=3,
                )
        else:
            z = z_series.to_numpy(dtype=float)
            weights = None
        return z, weights

    def fit(self) -> BunchingResult:
        """
        Run the bunching estimator.

        Returns
        -------
        BunchingResult
        """
        z, weights = self._prepare_data()
        self._estimator = BunchingEstimator(
            z=z,
            threshold=self.threshold,
            weights=weights,
            **self._estimator_kwargs,
        )
        self._result = self._estimator.fit()
        return self._result

    def plot(
        self,
        figsize: tuple[float, float] = (10, 6),
        title: Optional[str] = None,
    ) -> matplotlib.figure.Figure:
        """
        Plot observed vs counterfactual density.

        Must call fit() first.
        """
        if self._estimator is None or self._result is None:
            raise RuntimeError("Call fit() before plot().")
        label = title or f"Bunching: {self.running_var} at {self.threshold:,.0f}"
        return self._estimator.plot(self._result, figsize=figsize, title=label)

    @property
    def result(self) -> Optional[BunchingResult]:
        """The BunchingResult from the last fit(), or None."""
        return self._result
