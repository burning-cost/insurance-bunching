"""
insurance-bunching
==================

Bunching estimators for insurance threshold gaming detection.

Detects excess mass at known pricing thresholds — NCD boundaries, deductible
levels, mileage bands, sum-insured round numbers — using the density
discontinuity approach from public economics (Saez 2010, Kleven 2016), adapted
for insurance data with exposure weighting and FCA Consumer Duty reporting.

Quick start
-----------
>>> import numpy as np
>>> from insurance_bunching import BunchingEstimator
>>> rng = np.random.default_rng(42)
>>> z = np.concatenate([rng.normal(5000, 1000, 9000), [5000] * 1000])
>>> est = BunchingEstimator(z, threshold=5000, n_boot=100)
>>> result = est.fit()
>>> print(result.B, result.B_se)
"""

from insurance_bunching.estimator import BunchingEstimator, BunchingResult
from insurance_bunching.exposure import ExposureWeightedBunching
from insurance_bunching.scanner import MultiThresholdScanner
from insurance_bunching.report import BunchingReport

__all__ = [
    "BunchingEstimator",
    "BunchingResult",
    "ExposureWeightedBunching",
    "MultiThresholdScanner",
    "BunchingReport",
]

__version__ = "0.1.0"
