"""
Shared fixtures for insurance-bunching tests.

Data generation strategy: we know the true excess mass because we construct it.
Start with a smooth lognormal/normal distribution, then add a spike at z*.
This lets us verify that B estimates are reasonable (positive, significant)
without knowing the exact analytic value (which depends on binning).
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def simple_bunching_data(rng):
    """
    10,000 obs from N(5000, 800^2) plus 500 bunched exactly at 5000.
    True B is positive — the exact value depends on binning but should be
    well above 2 standard errors.
    """
    smooth = rng.normal(5000, 800, 9500)
    bunched = np.full(500, 5000.0)
    z = np.concatenate([smooth, bunched])
    return z, 5000.0


@pytest.fixture
def weighted_bunching_data(rng):
    """
    Same as simple_bunching_data but with exposure weights drawn from
    Uniform(0.5, 1.5). Weighted estimate should differ from unweighted.
    """
    smooth = rng.normal(5000, 800, 9500)
    bunched = np.full(500, 5000.0)
    z = np.concatenate([smooth, bunched])
    weights = rng.uniform(0.5, 1.5, len(z))
    return z, weights, 5000.0


@pytest.fixture
def no_bunching_data(rng):
    """
    Pure N(5000, 800) — no added spike. B should be small and insignificant.
    """
    z = rng.normal(5000, 800, 5000)
    return z, 5000.0


@pytest.fixture
def lognormal_sum_insured(rng):
    """
    Log-normal sum insured data (realistic for buildings insurance).
    Bunching at GBP 50,000 — a common band boundary.
    """
    smooth = np.exp(rng.normal(np.log(50_000), 0.5, 9000))
    bunched = np.full(1000, 50_000.0)
    z = np.concatenate([smooth, bunched])
    weights = rng.uniform(0.8, 1.2, len(z))
    return z, weights, 50_000.0


@pytest.fixture
def policy_dataframe(rng):
    """
    Motor policy DataFrame with mileage and earned exposure.
    Bunching at 10,000 miles (common mileage band boundary).
    """
    n = 10_000
    mileage = np.concatenate([
        rng.normal(10_000, 2000, int(n * 0.9)),
        np.full(int(n * 0.1), 10_000.0),
    ])
    earned_years = rng.uniform(0.5, 1.0, len(mileage))
    age = rng.integers(17, 80, len(mileage))
    return pd.DataFrame({
        "mileage": mileage,
        "earned_years": earned_years,
        "age": age,
    })


@pytest.fixture
def multi_threshold_data(rng):
    """
    Data with genuine bunching at 5000 and 10000, none at 7500.
    Uses uniform distribution so no threshold has natural excess mass.
    """
    # Uniform over [2000, 14000] -- no location preference
    smooth = rng.uniform(2000, 14000, 8000)
    bunched_5k = np.full(600, 5000.0)
    bunched_10k = np.full(400, 10000.0)
    z = np.concatenate([smooth, bunched_5k, bunched_10k])
    return z, [3000.0, 5000.0, 7500.0, 10000.0, 12000.0]
