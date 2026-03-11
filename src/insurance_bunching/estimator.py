"""
BunchingEstimator — core estimator for continuous running variables.

The methodology follows Kleven (2016) "Bunching Estimators" with the
iterative correction procedure that accounts for the mechanical shift of
mass from above z* into the bunching window. Without this correction the
polynomial fit is biased upward in the exclusion zone.

Insurance extension: exposure weighting. A sum-insured distribution drawn
from a policy file should weight by earned exposure (car-years, house-years)
rather than raw policy count. This changes both the density and the
interpretation of B — it becomes excess mass per unit of exposure.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.figure

from insurance_bunching._utils import (
    silverman_binwidth,
    bin_data,
    build_polynomial_features,
    fit_counterfactual_wls,
)


@dataclass
class BunchingResult:
    """
    Results from a BunchingEstimator.fit() call.

    Attributes
    ----------
    B : float
        Normalised excess mass. B = (observed - counterfactual) / counterfactual_at_z*.
        B=1 means excess mass equals one bin's worth of counterfactual density.
    B_se : float
        Bootstrap standard error of B.
    B_ci : tuple of (float, float)
        95% percentile bootstrap confidence interval for B.
    p_value : float
        Two-sided p-value for H0: B=0 from bootstrap distribution.
    elasticity : float or None
        Kink elasticity (if threshold_type='kink' and tax rates provided).
        None if not computed.
    elasticity_ci : tuple or None
        95% CI for elasticity. None if not computed.
    marginal_buncher : float or None
        Estimated z** — upper bound of bunching region for notch estimator.
        None if notch=False.
    counterfactual : pd.DataFrame
        Per-bin table with columns: bin_centre, observed, counterfactual,
        excess, in_exclusion_window.
    threshold : float
        The threshold z* used.
    binwidth : float
        Bin width used.
    poly_degree : int
        Polynomial degree used.
    n_obs : int
        Number of observations.
    n_boot : int
        Number of bootstrap replications.
    converged : bool
        Whether iterative correction converged.
    """

    B: float
    B_se: float
    B_ci: tuple[float, float]
    p_value: float
    elasticity: Optional[float]
    elasticity_ci: Optional[tuple[float, float]]
    marginal_buncher: Optional[float]
    counterfactual: pd.DataFrame
    threshold: float
    binwidth: float
    poly_degree: int
    n_obs: int
    n_boot: int
    converged: bool
    _boot_B: npt.NDArray[np.floating] = field(default_factory=lambda: np.array([]))

    def summary(self) -> str:
        """Return a text summary of the bunching estimate."""
        lines = [
            "=" * 60,
            "Bunching Estimate",
            "=" * 60,
            f"  Threshold (z*):       {self.threshold:,.2f}",
            f"  Bin width:            {self.binwidth:.4f}",
            f"  Polynomial degree:    {self.poly_degree}",
            f"  Observations:         {self.n_obs:,}",
            f"  Bootstrap reps:       {self.n_boot}",
            "",
            f"  Excess mass B:        {self.B:.4f}",
            f"  B std error:          {self.B_se:.4f}",
            f"  B 95% CI:             ({self.B_ci[0]:.4f}, {self.B_ci[1]:.4f})",
            f"  p-value (H0: B=0):    {self.p_value:.4f}",
            "",
        ]
        if self.elasticity is not None:
            lines += [
                f"  Kink elasticity:      {self.elasticity:.4f}",
                f"  Elasticity 95% CI:   ({self.elasticity_ci[0]:.4f}, {self.elasticity_ci[1]:.4f})",
                "",
            ]
        if self.marginal_buncher is not None:
            lines.append(f"  Marginal buncher z**: {self.marginal_buncher:,.2f}")
            lines.append("")
        lines += [
            f"  Converged:            {self.converged}",
            "=" * 60,
        ]
        return "\n".join(lines)


class BunchingEstimator:
    """
    Bunching estimator for continuous running variables.

    Estimates excess mass at a known threshold z* using a polynomial
    counterfactual with iterative correction for the missing-mass bias.

    Parameters
    ----------
    z : array-like
        Running variable (e.g., mileage, sum insured, age).
    threshold : float
        The threshold z* at which bunching is hypothesised.
    binwidth : float or None
        Bin width. If None, uses Silverman's rule / 10.
    poly_degree : int
        Degree of polynomial for counterfactual. Default 9.
    excl_left : int
        Number of bins to exclude LEFT of threshold (inclusive). Default 2.
    excl_right : int
        Number of bins to exclude RIGHT of threshold (inclusive). Default 2.
    weights : array-like or None
        Per-observation exposure weights (e.g., earned car-years). If None,
        all observations get weight 1.
    round_numbers : list of float or None
        Round-number values to control for with fixed effects in the
        polynomial regression (e.g., [5000, 10000, 15000]).
    n_boot : int
        Bootstrap replications for SE and CI. Default 200.
    notch : bool
        If True, estimate notch elasticity and infer marginal buncher z**.
        Default False (kink mode).
    t0 : float or None
        Pre-threshold marginal rate (for kink elasticity). Required if you
        want elasticity estimates.
    t1 : float or None
        Post-threshold marginal rate.
    seed : int or None
        Random seed for bootstrap.
    max_iter : int
        Maximum iterations for counterfactual correction. Default 100.
    tol : float
        Convergence tolerance for iterative correction. Default 1e-6.

    Examples
    --------
    >>> import numpy as np
    >>> from insurance_bunching import BunchingEstimator
    >>> rng = np.random.default_rng(0)
    >>> # 9000 from smooth distribution + 1000 bunched at threshold
    >>> z = np.concatenate([rng.normal(5000, 800, 9000), [5000] * 1000])
    >>> est = BunchingEstimator(z, threshold=5000, n_boot=50, seed=0)
    >>> result = est.fit()
    >>> assert result.B > 1.0  # clear bunching
    """

    def __init__(
        self,
        z: npt.ArrayLike,
        threshold: float,
        binwidth: Optional[float] = None,
        poly_degree: int = 9,
        excl_left: int = 2,
        excl_right: int = 2,
        weights: Optional[npt.ArrayLike] = None,
        round_numbers: Optional[list[float]] = None,
        n_boot: int = 200,
        notch: bool = False,
        t0: Optional[float] = None,
        t1: Optional[float] = None,
        seed: Optional[int] = None,
        max_iter: int = 100,
        tol: float = 1e-6,
    ) -> None:
        self.z = np.asarray(z, dtype=float)
        self.threshold = float(threshold)
        self.poly_degree = poly_degree
        self.excl_left = excl_left
        self.excl_right = excl_right
        self.round_numbers = round_numbers or []
        self.n_boot = n_boot
        self.notch = notch
        self.t0 = t0
        self.t1 = t1
        self.seed = seed
        self.max_iter = max_iter
        self.tol = tol

        if weights is not None:
            self.weights: Optional[npt.NDArray[np.floating]] = np.asarray(weights, dtype=float)
            if len(self.weights) != len(self.z):
                raise ValueError(
                    f"weights length {len(self.weights)} != z length {len(self.z)}"
                )
        else:
            self.weights = None

        if binwidth is not None:
            self.binwidth = float(binwidth)
        else:
            self.binwidth = silverman_binwidth(self.z)

        self._result: Optional[BunchingResult] = None

    def _build_exclusion_mask(
        self,
        bin_centres: npt.NDArray[np.floating],
    ) -> npt.NDArray[np.bool_]:
        """
        Build boolean mask: True = bin is in exclusion window.

        The window is [threshold - excl_left * binwidth,
                       threshold + excl_right * binwidth].
        """
        dist = (bin_centres - self.threshold) / self.binwidth
        # dist < 0: left of threshold; dist >= 0: right of threshold
        # excl_left bins to the left, excl_right bins to the right
        mask = (dist >= -self.excl_left - 0.5) & (dist <= self.excl_right + 0.5)
        return mask

    def _estimate_once(
        self,
        z: npt.NDArray[np.floating],
        weights: Optional[npt.NDArray[np.floating]],
    ) -> tuple[float, npt.NDArray, npt.NDArray, npt.NDArray, bool, Optional[float]]:
        """
        Core estimation: returns B_hat, bin_centres, observed, counterfactual,
        converged flag, and marginal_buncher.
        """
        bin_centres, bin_counts, bin_poly_weights = bin_data(
            z, self.binwidth, self.threshold, weights
        )
        X = build_polynomial_features(
            bin_centres, self.threshold, self.poly_degree, self.round_numbers
        )
        excl_mask = self._build_exclusion_mask(bin_centres)
        threshold_idx = np.argmin(np.abs(bin_centres - self.threshold))

        # Iterative correction
        observed = bin_counts.copy()
        corrected_counts = bin_counts.copy()
        B_old = 0.0
        converged = False

        for iteration in range(self.max_iter):
            y_hat = fit_counterfactual_wls(X, corrected_counts, bin_poly_weights, excl_mask)
            cf_at_threshold = y_hat[threshold_idx]
            if cf_at_threshold <= 0:
                cf_at_threshold = np.mean(y_hat[~excl_mask])

            # Excess mass in exclusion window
            excess = np.sum(observed[excl_mask] - y_hat[excl_mask])
            B_new = excess / cf_at_threshold if cf_at_threshold > 0 else 0.0

            if abs(B_new - B_old) < self.tol:
                converged = True
                break

            B_old = B_new

            # Redistribute missing mass above threshold (Kleven 2016 correction)
            # The excess mass in the window came from above z* — add it back
            # proportionally to bins above the exclusion window
            above_excl = np.where(
                (bin_centres > self.threshold + self.excl_right * self.binwidth)
            )[0]
            if len(above_excl) > 0 and excess > 0:
                # Distribute excess uniformly above excl window
                extra_per_bin = excess / len(above_excl)
                corrected_counts = bin_counts.copy()
                corrected_counts[above_excl] += extra_per_bin

        if not converged:
            warnings.warn(
                f"Iterative correction did not converge after {self.max_iter} iterations. "
                "Consider increasing max_iter or checking your data.",
                RuntimeWarning,
                stacklevel=4,
            )

        # Final counterfactual prediction
        y_hat = fit_counterfactual_wls(X, corrected_counts, bin_poly_weights, excl_mask)
        cf_at_threshold = y_hat[threshold_idx]
        if cf_at_threshold <= 0:
            cf_at_threshold = np.mean(y_hat[~excl_mask])

        excess = np.sum(observed[excl_mask] - y_hat[excl_mask])
        B_hat = excess / cf_at_threshold if cf_at_threshold > 0 else 0.0

        # Marginal buncher for notch mode
        marginal_buncher = None
        if self.notch:
            marginal_buncher = self._infer_marginal_buncher(
                bin_centres, observed, y_hat, cf_at_threshold
            )

        return B_hat, bin_centres, observed, y_hat, converged, marginal_buncher

    def _infer_marginal_buncher(
        self,
        bin_centres: npt.NDArray,
        observed: npt.NDArray,
        counterfactual: npt.NDArray,
        cf_at_threshold: float,
    ) -> Optional[float]:
        """
        Infer z** (marginal buncher) from missing mass above threshold.

        For a notch, bunchers come from the range [z*, z**]. The missing
        mass above z* (where observed < counterfactual) should equal the
        excess mass below. We find z** as the point where cumulative
        missing mass matches excess mass.
        """
        above_threshold = bin_centres > self.threshold
        excess_mass = np.sum(
            np.maximum(0, observed[~above_threshold] - counterfactual[~above_threshold])
        )
        if excess_mass <= 0:
            return None

        missing_cumulative = 0.0
        for i, centre in enumerate(bin_centres):
            if centre <= self.threshold:
                continue
            missing = counterfactual[i] - observed[i]
            if missing > 0:
                missing_cumulative += missing
            if missing_cumulative >= excess_mass:
                return float(centre)
        return None

    def _compute_elasticity(
        self, B: float, B_boot: npt.NDArray
    ) -> tuple[Optional[float], Optional[tuple[float, float]]]:
        """Compute kink elasticity from B estimate."""
        if self.t0 is None or self.t1 is None:
            return None, None
        if self.t0 >= 1.0 or self.t1 >= 1.0:
            raise ValueError("Tax rates must be < 1.0")
        if self.t0 == self.t1:
            return None, None

        log_ratio = np.log((1 - self.t0) / (1 - self.t1))
        if log_ratio == 0:
            return None, None

        e = B / (self.threshold * log_ratio)

        # Bootstrap CI for elasticity
        e_boot = B_boot / (self.threshold * log_ratio)
        e_ci = (float(np.percentile(e_boot, 2.5)), float(np.percentile(e_boot, 97.5)))
        return float(e), e_ci

    def fit(self) -> BunchingResult:
        """
        Estimate bunching at the threshold.

        Returns
        -------
        BunchingResult
            Full results including B, SE, CI, counterfactual DataFrame,
            and optional elasticity.
        """
        rng = np.random.default_rng(self.seed)

        # Point estimate
        B_hat, bin_centres, observed, counterfactual, converged, marginal_buncher = (
            self._estimate_once(self.z, self.weights)
        )

        # Bootstrap
        n = len(self.z)
        B_boot = np.zeros(self.n_boot)

        for b in range(self.n_boot):
            idx = rng.integers(0, n, size=n)
            z_b = self.z[idx]
            w_b = self.weights[idx] if self.weights is not None else None
            B_b, *_ = self._estimate_once(z_b, w_b)
            B_boot[b] = B_b

        B_se = float(np.std(B_boot, ddof=1))
        B_ci = (float(np.percentile(B_boot, 2.5)), float(np.percentile(B_boot, 97.5)))

        # P-value: fraction of bootstrap B that are <= 0 (two-sided)
        # Using the bootstrap distribution centred at B_hat
        B_centred = B_boot - B_hat
        p_value = float(
            2 * min(
                np.mean(B_centred >= B_hat),
                np.mean(B_centred <= -B_hat),
                0.5,
            )
        )
        # More standard: fraction of |B_boot| that are >= |B_hat| under H0: B=0
        p_value = float(np.mean(np.abs(B_boot - np.mean(B_boot)) >= np.abs(B_hat - np.mean(B_boot))))
        p_value = max(p_value, 1.0 / self.n_boot)

        # Elasticity
        elasticity, elasticity_ci = self._compute_elasticity(B_hat, B_boot)

        # Build counterfactual DataFrame
        excl_mask = self._build_exclusion_mask(bin_centres)
        excess = observed - counterfactual
        cf_df = pd.DataFrame({
            "bin_centre": bin_centres,
            "observed": observed,
            "counterfactual": counterfactual,
            "excess": excess,
            "in_exclusion_window": excl_mask,
        })

        result = BunchingResult(
            B=float(B_hat),
            B_se=B_se,
            B_ci=B_ci,
            p_value=p_value,
            elasticity=elasticity,
            elasticity_ci=elasticity_ci,
            marginal_buncher=marginal_buncher,
            counterfactual=cf_df,
            threshold=self.threshold,
            binwidth=self.binwidth,
            poly_degree=self.poly_degree,
            n_obs=len(self.z),
            n_boot=self.n_boot,
            converged=converged,
            _boot_B=B_boot,
        )
        self._result = result
        return result

    def plot(
        self,
        result: Optional[BunchingResult] = None,
        figsize: tuple[float, float] = (10, 6),
        title: Optional[str] = None,
    ) -> matplotlib.figure.Figure:
        """
        Plot observed vs counterfactual density with bunching window shaded.

        Parameters
        ----------
        result : BunchingResult, optional
            If None, uses the last fit() result.
        figsize : tuple
            Figure size.
        title : str, optional
            Plot title. Defaults to "Bunching at z* = {threshold}".

        Returns
        -------
        matplotlib.figure.Figure
        """
        if result is None:
            if self._result is None:
                raise RuntimeError("Call fit() before plot().")
            result = self._result

        fig, ax = plt.subplots(figsize=figsize)

        df = result.counterfactual
        ax.bar(
            df["bin_centre"],
            df["observed"],
            width=result.binwidth * 0.9,
            color="steelblue",
            alpha=0.6,
            label="Observed",
        )
        ax.plot(
            df["bin_centre"],
            df["counterfactual"],
            color="firebrick",
            linewidth=2,
            label="Counterfactual",
        )

        # Shade exclusion window
        excl = df[df["in_exclusion_window"]]
        if len(excl) > 0:
            ax.axvspan(
                excl["bin_centre"].min() - result.binwidth / 2,
                excl["bin_centre"].max() + result.binwidth / 2,
                alpha=0.15,
                color="orange",
                label="Exclusion window",
            )

        ax.axvline(result.threshold, color="black", linewidth=1.5, linestyle="--", label=f"z* = {result.threshold:,.0f}")

        significance = "***" if result.p_value < 0.01 else "**" if result.p_value < 0.05 else "*" if result.p_value < 0.1 else ""
        ax.set_title(
            title or f"Bunching at z* = {result.threshold:,.0f}",
            fontsize=13,
        )
        ax.set_xlabel("Running variable")
        ax.set_ylabel("Count / exposure-weighted density")

        info_text = f"B = {result.B:.3f} ({result.B_se:.3f}){significance}\n95% CI: ({result.B_ci[0]:.3f}, {result.B_ci[1]:.3f})\np = {result.p_value:.3f}"
        ax.text(
            0.97, 0.97, info_text,
            transform=ax.transAxes,
            va="top", ha="right",
            fontsize=9,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
        )

        ax.legend(fontsize=9)
        fig.tight_layout()
        return fig
