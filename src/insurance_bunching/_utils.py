"""
Internal utilities for insurance-bunching.

These are not part of the public API.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from typing import Optional


def silverman_binwidth(z: npt.NDArray[np.floating]) -> float:
    """
    Estimate bin width using Silverman's rule-of-thumb divided by 10.

    The factor-of-10 downscaling from standard bandwidth selection is the
    convention in the bunching literature (Kleven 2016). Silverman gives a
    smooth density estimator; we want narrow bins to see the spike at z*.

    Parameters
    ----------
    z : array
        Running variable observations.

    Returns
    -------
    float
        Bin width.
    """
    n = len(z)
    if n < 2:
        raise ValueError("Need at least 2 observations to estimate bin width.")
    sigma = np.std(z, ddof=1)
    iqr = np.percentile(z, 75) - np.percentile(z, 25)
    # Silverman's rule uses min(std, IQR/1.34)
    s = min(sigma, iqr / 1.34) if iqr > 0 else sigma
    if s == 0:
        raise ValueError("Running variable has zero variance — cannot estimate bin width.")
    bw = 1.06 * s * n ** (-0.2)
    # Divide by 10 as per bunching convention
    return bw / 10.0


def make_bins(
    z: npt.NDArray[np.floating],
    binwidth: float,
    threshold: float,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    Create bins centred on the threshold.

    Bins are constructed so that the threshold z* falls exactly on a bin
    edge boundary, ensuring the kink/notch aligns cleanly with bin
    boundaries. The bin centres are returned.

    Parameters
    ----------
    z : array
        Running variable.
    binwidth : float
        Width of each bin.
    threshold : float
        Threshold z* — bins are anchored here.

    Returns
    -------
    bin_centres : array
        Centre of each bin.
    counts : array
        Observation counts (or sum of weights) per bin. Raw counts here;
        weighted version in bin_data().
    """
    z_min = z.min()
    z_max = z.max()

    # Extend range slightly to capture all observations
    left_edge = threshold - np.ceil((threshold - z_min) / binwidth) * binwidth
    right_edge = threshold + np.ceil((z_max - threshold) / binwidth) * binwidth

    edges = np.arange(left_edge, right_edge + binwidth * 0.5, binwidth)
    counts, _ = np.histogram(z, bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return centres, counts.astype(float)


def bin_data(
    z: npt.NDArray[np.floating],
    binwidth: float,
    threshold: float,
    weights: Optional[npt.NDArray[np.floating]] = None,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """
    Bin observations and compute bin counts and total exposure weights.

    Parameters
    ----------
    z : array
        Running variable.
    binwidth : float
        Bin width.
    threshold : float
        Threshold (bins anchored here).
    weights : array, optional
        Per-observation exposure weights. If None, all weights = 1.

    Returns
    -------
    bin_centres : array
    bin_counts : array
        Sum of weights per bin (= raw count if weights is None).
    bin_poly_weights : array
        Same as bin_counts — used as WLS weights in polynomial regression.
    """
    if weights is None:
        weights = np.ones(len(z))

    z_min = z.min()
    z_max = z.max()
    left_edge = threshold - np.ceil((threshold - z_min) / binwidth) * binwidth
    right_edge = threshold + np.ceil((z_max - threshold) / binwidth) * binwidth
    edges = np.arange(left_edge, right_edge + binwidth * 0.5, binwidth)

    n_bins = len(edges) - 1
    bin_counts = np.zeros(n_bins)
    bin_poly_weights = np.zeros(n_bins)

    # Assign each observation to a bin
    bin_idx = np.searchsorted(edges, z, side="right") - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    np.add.at(bin_counts, bin_idx, weights)
    np.add.at(bin_poly_weights, bin_idx, weights)

    centres = 0.5 * (edges[:-1] + edges[1:])
    return centres, bin_counts, bin_poly_weights


def build_polynomial_features(
    bin_centres: npt.NDArray[np.floating],
    threshold: float,
    poly_degree: int,
    round_numbers: Optional[list[float]] = None,
) -> npt.NDArray[np.floating]:
    """
    Build design matrix for the counterfactual polynomial regression.

    The running variable is demeaned at the threshold before raising to
    powers. This improves numerical stability and interpretability.
    Round-number fixed effects are added as indicator columns.

    Parameters
    ----------
    bin_centres : array
        Bin centre values.
    threshold : float
        z* — demeaning point.
    poly_degree : int
        Polynomial degree.
    round_numbers : list of float, optional
        Round-number values to add as fixed effects. Each becomes an
        indicator column that is 1 for the bin containing that number.

    Returns
    -------
    X : 2D array of shape (n_bins, poly_degree + 1 + len(round_numbers))
    """
    z_centred = bin_centres - threshold
    # Vandermonde matrix (degree 0 through poly_degree)
    X = np.column_stack([z_centred ** k for k in range(poly_degree + 1)])

    if round_numbers:
        binwidth_approx = np.median(np.diff(bin_centres))
        for rn in round_numbers:
            indicator = (np.abs(bin_centres - rn) <= binwidth_approx * 0.5).astype(float)
            X = np.column_stack([X, indicator])

    return X


def fit_counterfactual_wls(
    X: npt.NDArray[np.floating],
    y: npt.NDArray[np.floating],
    poly_weights: npt.NDArray[np.floating],
    excl_mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.floating]:
    """
    Fit WLS polynomial to bins outside the exclusion window.

    Parameters
    ----------
    X : design matrix (n_bins, n_features)
    y : bin counts (n_bins,)
    poly_weights : WLS weights per bin (n_bins,)
    excl_mask : bool array, True = excluded bin (in bunching window)

    Returns
    -------
    y_hat : predicted counterfactual counts for ALL bins.
    """
    fit_mask = ~excl_mask
    X_fit = X[fit_mask]
    y_fit = y[fit_mask]
    w_fit = poly_weights[fit_mask]

    # WLS via normal equations with weight matrix
    W = np.diag(w_fit)
    XtW = X_fit.T @ W
    XtWX = XtW @ X_fit
    XtWy = XtW @ y_fit

    try:
        coeffs = np.linalg.solve(XtWX, XtWy)
    except np.linalg.LinAlgError:
        coeffs, _, _, _ = np.linalg.lstsq(XtWX, XtWy, rcond=None)

    y_hat = X @ coeffs
    return y_hat
