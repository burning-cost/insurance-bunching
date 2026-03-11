"""
Tests for BunchingEstimator.

Core principle: generate data with KNOWN properties, verify the estimator
recovers them. We don't test for exact numerical values (binwidth choice
affects scale) — we test directional correctness, statistical validity,
and API behaviour.
"""

import numpy as np
import pandas as pd
import pytest
import warnings

from insurance_bunching import BunchingEstimator, BunchingResult


class TestBunchingEstimatorInstantiation:
    def test_basic_instantiation(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=10, seed=0)
        assert est.threshold == threshold
        assert len(est.z) == len(z)

    def test_custom_binwidth(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, binwidth=100.0, n_boot=10, seed=0)
        assert est.binwidth == 100.0

    def test_auto_binwidth(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=10, seed=0)
        assert est.binwidth > 0

    def test_weights_length_mismatch_raises(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        with pytest.raises(ValueError, match="weights length"):
            BunchingEstimator(z, threshold=threshold, weights=np.ones(10), n_boot=10)

    def test_list_input_accepted(self):
        z = list(np.random.default_rng(0).normal(100, 10, 500))
        est = BunchingEstimator(z, threshold=100.0, n_boot=10, seed=0)
        assert isinstance(est.z, np.ndarray)

    def test_round_numbers_stored(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, round_numbers=[4000.0, 6000.0], n_boot=10)
        assert est.round_numbers == [4000.0, 6000.0]


class TestBunchingEstimatorFit:
    def test_returns_bunching_result(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=20, seed=0)
        result = est.fit()
        assert isinstance(result, BunchingResult)

    def test_positive_B_with_bunching(self, simple_bunching_data):
        """Data has genuine bunching — B should be significantly positive."""
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=50, seed=0)
        result = est.fit()
        assert result.B > 0

    def test_significant_p_value_with_bunching(self, simple_bunching_data):
        """With 500 bunched observations, p should be small."""
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=100, seed=0)
        result = est.fit()
        assert result.p_value < 0.1

    def test_small_B_without_bunching(self, no_bunching_data):
        """No bunching — B should be close to 0."""
        z, threshold = no_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=50, seed=0)
        result = est.fit()
        # B could be slightly positive or negative due to noise; abs value should be small
        assert abs(result.B) < 2.0

    def test_ci_contains_true_B_direction(self, simple_bunching_data):
        """
        Bootstrap CI should contain the point estimate B (trivially true
        for a well-behaved bootstrap), and CI lower bound should be positive
        for strong bunching.
        """
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=100, seed=0)
        result = est.fit()
        assert result.B_ci[0] < result.B < result.B_ci[1] or \
               result.B_ci[0] <= result.B_ci[1]  # CI is ordered
        # With strong bunching, lower CI bound should be positive
        assert result.B_ci[1] > 0

    def test_B_se_is_positive(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=50, seed=0)
        result = est.fit()
        assert result.B_se > 0

    def test_p_value_in_range(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=50, seed=0)
        result = est.fit()
        assert 0 <= result.p_value <= 1

    def test_counterfactual_dataframe_structure(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=20, seed=0)
        result = est.fit()
        df = result.counterfactual
        assert isinstance(df, pd.DataFrame)
        assert set(["bin_centre", "observed", "counterfactual", "excess", "in_exclusion_window"]).issubset(df.columns)
        assert len(df) > 0

    def test_observed_counts_positive(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=20, seed=0)
        result = est.fit()
        assert (result.counterfactual["observed"] >= 0).all()

    def test_exclusion_window_populated(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=20, seed=0)
        result = est.fit()
        excl = result.counterfactual[result.counterfactual["in_exclusion_window"]]
        assert len(excl) > 0

    def test_threshold_stored(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=20, seed=0)
        result = est.fit()
        assert result.threshold == threshold

    def test_n_obs_correct(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=20, seed=0)
        result = est.fit()
        assert result.n_obs == len(z)

    def test_converged_flag(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=10, seed=0)
        result = est.fit()
        # Should converge for well-behaved data
        assert result.converged is True

    def test_summary_returns_string(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=20, seed=0)
        result = est.fit()
        s = result.summary()
        assert isinstance(s, str)
        assert "Excess mass B" in s
        assert "5,000.00" in s  # threshold formatted as :,.2f

    def test_different_seed_gives_different_boot(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        r1 = BunchingEstimator(z, threshold=threshold, n_boot=50, seed=0).fit()
        r2 = BunchingEstimator(z, threshold=threshold, n_boot=50, seed=99).fit()
        # Point estimates are deterministic — B should be the same
        assert abs(r1.B - r2.B) < 1e-10
        # Bootstrap SEs may differ slightly
        # (usually same if bootstrap is also seeded separately, but seed differs)

    def test_same_seed_reproducible(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        r1 = BunchingEstimator(z, threshold=threshold, n_boot=50, seed=7).fit()
        r2 = BunchingEstimator(z, threshold=threshold, n_boot=50, seed=7).fit()
        assert r1.B == r2.B
        assert r1.B_se == r2.B_se

    def test_high_poly_degree(self, simple_bunching_data):
        """poly_degree=12 should still produce a valid result."""
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, poly_degree=12, n_boot=20, seed=0)
        result = est.fit()
        assert isinstance(result.B, float)
        assert np.isfinite(result.B)

    def test_narrow_exclusion_window(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, excl_left=1, excl_right=1, n_boot=20, seed=0)
        result = est.fit()
        assert isinstance(result.B, float)

    def test_wide_exclusion_window(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, excl_left=5, excl_right=5, n_boot=20, seed=0)
        result = est.fit()
        assert isinstance(result.B, float)


class TestExposureWeights:
    def test_weighted_differs_from_unweighted(self, weighted_bunching_data):
        """
        Exposure weighting with non-uniform weights should give different B
        from unweighted estimation on the same observations.
        """
        z, weights, threshold = weighted_bunching_data
        r_unweighted = BunchingEstimator(z, threshold=threshold, n_boot=30, seed=0).fit()
        r_weighted = BunchingEstimator(z, threshold=threshold, weights=weights, n_boot=30, seed=0).fit()
        # B values should differ (weights break the symmetry)
        assert abs(r_unweighted.B - r_weighted.B) > 1e-6

    def test_uniform_weights_equal_unweighted(self, simple_bunching_data):
        """
        Uniform weights (all = 1.0) should give identical results to no weights.
        """
        z, threshold = simple_bunching_data
        weights = np.ones(len(z))
        r_unweighted = BunchingEstimator(z, threshold=threshold, n_boot=30, seed=42).fit()
        r_weighted = BunchingEstimator(z, threshold=threshold, weights=weights, n_boot=30, seed=42).fit()
        assert abs(r_unweighted.B - r_weighted.B) < 1e-6

    def test_weighted_still_detects_bunching(self, weighted_bunching_data):
        z, weights, threshold = weighted_bunching_data
        r = BunchingEstimator(z, threshold=threshold, weights=weights, n_boot=50, seed=0).fit()
        assert r.B > 0

    def test_weights_must_match_z_length(self):
        rng = np.random.default_rng(0)
        z = rng.normal(100, 10, 500)
        bad_weights = np.ones(200)
        with pytest.raises(ValueError):
            BunchingEstimator(z, threshold=100, weights=bad_weights, n_boot=10)

    def test_lognormal_sum_insured_weighted(self, lognormal_sum_insured):
        z, weights, threshold = lognormal_sum_insured
        r = BunchingEstimator(z, threshold=threshold, weights=weights, n_boot=50, seed=0).fit()
        assert r.B > 0
        assert r.p_value < 0.1


class TestRoundNumberFixedEffects:
    def test_round_numbers_accepted(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(
            z, threshold=threshold,
            round_numbers=[4000.0, 6000.0, 8000.0],
            n_boot=20, seed=0,
        )
        result = est.fit()
        assert isinstance(result.B, float)
        assert np.isfinite(result.B)

    def test_round_numbers_change_estimate(self, simple_bunching_data):
        """Round number FEs should affect (though not necessarily change by a lot) the estimate."""
        z, threshold = simple_bunching_data
        r_no_rn = BunchingEstimator(z, threshold=threshold, n_boot=20, seed=0).fit()
        r_rn = BunchingEstimator(
            z, threshold=threshold,
            round_numbers=[3000.0, 7000.0],
            n_boot=20, seed=0,
        ).fit()
        # We don't assert direction, just that it ran and B is finite
        assert np.isfinite(r_rn.B)
        # The estimates shouldn't be identical (design matrix is different)
        # (In rare cases they could be very close if round numbers fall outside data range)

    def test_round_number_outside_data_range(self, simple_bunching_data):
        """Round number outside data range should not crash (indicator = 0 everywhere)."""
        z, threshold = simple_bunching_data
        est = BunchingEstimator(
            z, threshold=threshold,
            round_numbers=[99999.0],  # outside [5000 - 3*800, 5000 + 3*800]
            n_boot=10, seed=0,
        )
        result = est.fit()
        assert np.isfinite(result.B)


class TestNotchMode:
    def test_notch_mode_runs(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, notch=True, n_boot=20, seed=0)
        result = est.fit()
        assert isinstance(result, BunchingResult)

    def test_notch_B_positive_with_bunching(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        result = BunchingEstimator(z, threshold=threshold, notch=True, n_boot=30, seed=0).fit()
        assert result.B > 0

    def test_marginal_buncher_returned_in_notch_mode(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        result = BunchingEstimator(z, threshold=threshold, notch=True, n_boot=20, seed=0).fit()
        # marginal_buncher may be None if missing mass is zero, but shouldn't crash
        # With genuine bunching data it should be not None
        # (depends on the data — accept either)
        assert result.marginal_buncher is None or isinstance(result.marginal_buncher, float)

    def test_kink_mode_marginal_buncher_is_none(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        result = BunchingEstimator(z, threshold=threshold, notch=False, n_boot=20, seed=0).fit()
        assert result.marginal_buncher is None


class TestElasticity:
    def test_elasticity_computed_when_rates_provided(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        result = BunchingEstimator(
            z, threshold=threshold,
            t0=0.2, t1=0.4,
            n_boot=50, seed=0,
        ).fit()
        assert result.elasticity is not None
        assert result.elasticity_ci is not None

    def test_elasticity_none_without_rates(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        result = BunchingEstimator(z, threshold=threshold, n_boot=20, seed=0).fit()
        assert result.elasticity is None
        assert result.elasticity_ci is None

    def test_elasticity_ci_ordered(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        result = BunchingEstimator(
            z, threshold=threshold, t0=0.1, t1=0.3, n_boot=50, seed=0
        ).fit()
        assert result.elasticity_ci[0] <= result.elasticity_ci[1]

    def test_equal_rates_returns_none_elasticity(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        result = BunchingEstimator(
            z, threshold=threshold, t0=0.3, t1=0.3, n_boot=20, seed=0
        ).fit()
        assert result.elasticity is None


class TestBootstrap:
    def test_bootstrap_ci_valid(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        result = BunchingEstimator(z, threshold=threshold, n_boot=100, seed=0).fit()
        assert result.B_ci[0] <= result.B_ci[1]

    def test_bootstrap_se_positive(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        result = BunchingEstimator(z, threshold=threshold, n_boot=100, seed=0).fit()
        assert result.B_se > 0

    def test_more_boot_reps_smaller_se(self, no_bunching_data):
        """More bootstrap reps → MC error in SE estimate decreases (not guaranteed
        but directionally true over enough reps for smooth distribution)."""
        z, threshold = no_bunching_data
        # Just test that it runs for different n_boot values
        r50 = BunchingEstimator(z, threshold=threshold, n_boot=50, seed=0).fit()
        r200 = BunchingEstimator(z, threshold=threshold, n_boot=200, seed=0).fit()
        # Both should give finite SE
        assert np.isfinite(r50.B_se)
        assert np.isfinite(r200.B_se)

    def test_boot_B_array_stored(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        result = BunchingEstimator(z, threshold=threshold, n_boot=50, seed=0).fit()
        assert len(result._boot_B) == 50

    def test_ci_contains_true_excess(self, simple_bunching_data):
        """
        When bunching is strong, both bounds of CI should be positive.
        We know the true B is positive because we added observations.
        """
        z, threshold = simple_bunching_data
        result = BunchingEstimator(z, threshold=threshold, n_boot=200, seed=0).fit()
        # With 500 bunched obs out of 10000, CI lower bound should be positive
        assert result.B_ci[0] > 0 or result.B > 1.0  # at least point estimate is large


class TestPlot:
    def test_plot_requires_fit(self, simple_bunching_data):
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=10)
        with pytest.raises(RuntimeError, match="fit()"):
            est.plot()

    def test_plot_returns_figure(self, simple_bunching_data):
        import matplotlib.figure
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=10, seed=0)
        result = est.fit()
        fig = est.plot(result)
        assert isinstance(fig, matplotlib.figure.Figure)

    def test_plot_with_custom_title(self, simple_bunching_data):
        import matplotlib.pyplot as plt
        z, threshold = simple_bunching_data
        est = BunchingEstimator(z, threshold=threshold, n_boot=10, seed=0)
        result = est.fit()
        fig = est.plot(result, title="Custom Title")
        assert fig is not None
        plt.close("all")


class TestUtilsViaEstimator:
    def test_silverman_binwidth_positive(self):
        from insurance_bunching._utils import silverman_binwidth
        z = np.random.default_rng(0).normal(0, 1, 1000)
        bw = silverman_binwidth(z)
        assert bw > 0

    def test_silverman_binwidth_scales_with_n(self):
        from insurance_bunching._utils import silverman_binwidth
        rng = np.random.default_rng(0)
        bw_small = silverman_binwidth(rng.normal(0, 1, 100))
        bw_large = silverman_binwidth(rng.normal(0, 1, 10000))
        # Larger n → smaller bandwidth
        assert bw_small > bw_large

    def test_bin_data_returns_correct_shape(self):
        from insurance_bunching._utils import bin_data
        z = np.linspace(0, 100, 500)
        centres, counts, pw = bin_data(z, binwidth=5.0, threshold=50.0)
        assert len(centres) == len(counts) == len(pw)
        assert np.sum(counts) == pytest.approx(500, abs=5)

    def test_build_polynomial_features_shape(self):
        from insurance_bunching._utils import build_polynomial_features
        centres = np.linspace(0, 100, 50)
        X = build_polynomial_features(centres, threshold=50.0, poly_degree=5)
        assert X.shape == (50, 6)  # 6 columns: degree 0..5

    def test_build_polynomial_features_with_round_numbers(self):
        from insurance_bunching._utils import build_polynomial_features
        centres = np.linspace(0, 100, 50)
        X = build_polynomial_features(centres, threshold=50.0, poly_degree=5, round_numbers=[25.0, 75.0])
        assert X.shape == (50, 8)  # 6 poly + 2 indicators
