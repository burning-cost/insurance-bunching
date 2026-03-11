"""
Tests for MultiThresholdScanner and BH correction.
"""

import numpy as np
import polars as pl
import pytest

from insurance_bunching import MultiThresholdScanner
from insurance_bunching.scanner import ThresholdResult


class TestBHCorrection:
    def test_bh_returns_correct_length(self):
        p = np.array([0.01, 0.03, 0.05, 0.20, 0.50])
        p_adj = MultiThresholdScanner.benjamini_hochberg(p, alpha=0.05)
        assert len(p_adj) == len(p)

    def test_bh_adjusted_gte_original(self):
        """BH p-adjusted should be >= original p-value."""
        p = np.array([0.001, 0.01, 0.05, 0.20, 0.50])
        p_adj = MultiThresholdScanner.benjamini_hochberg(p, alpha=0.05)
        assert np.all(p_adj >= p - 1e-10)

    def test_bh_empty_input(self):
        p = np.array([])
        p_adj = MultiThresholdScanner.benjamini_hochberg(p, alpha=0.05)
        assert len(p_adj) == 0

    def test_bh_single_pvalue(self):
        p = np.array([0.03])
        p_adj = MultiThresholdScanner.benjamini_hochberg(p, alpha=0.05)
        assert len(p_adj) == 1
        assert p_adj[0] == pytest.approx(0.03, abs=1e-10)

    def test_bh_monotone_adjusted(self):
        """BH-adjusted p-values should be monotone non-decreasing in rank order."""
        p = np.array([0.001, 0.01, 0.05, 0.15, 0.50])
        order = np.argsort(p)
        p_adj = MultiThresholdScanner.benjamini_hochberg(p, alpha=0.05)
        p_adj_sorted = p_adj[order]
        assert np.all(np.diff(p_adj_sorted) >= -1e-10)

    def test_bh_all_significant(self):
        """All very small p-values should all be significant after BH."""
        p = np.array([1e-10, 2e-10, 3e-10])
        p_adj = MultiThresholdScanner.benjamini_hochberg(p, alpha=0.05)
        assert np.all(p_adj < 0.05)

    def test_bh_all_non_significant(self):
        """All large p-values should remain non-significant after BH."""
        p = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
        p_adj = MultiThresholdScanner.benjamini_hochberg(p, alpha=0.05)
        assert np.all(p_adj > 0.05)

    def test_bh_adjusted_capped_at_1(self):
        p = np.array([0.5, 0.6, 0.7])
        p_adj = MultiThresholdScanner.benjamini_hochberg(p, alpha=0.05)
        assert np.all(p_adj <= 1.0)


class TestMultiThresholdScannerInstantiation:
    def test_basic_instantiation(self, multi_threshold_data):
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds, n_boot=10, seed=0)
        assert len(scanner.thresholds) == len(thresholds)

    def test_thresholds_sorted(self, multi_threshold_data):
        z, _ = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=[7500, 3000, 10000], n_boot=10, seed=0)
        assert scanner.thresholds == [3000, 7500, 10000]

    def test_with_weights(self, multi_threshold_data, rng):
        z, thresholds = multi_threshold_data
        weights = rng.uniform(0.5, 1.5, len(z))
        scanner = MultiThresholdScanner(z, thresholds=thresholds, weights=weights, n_boot=10, seed=0)
        assert scanner.weights is not None


class TestMultiThresholdScannerScan:
    def test_scan_returns_polars_dataframe(self, multi_threshold_data):
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds, n_boot=20, seed=0)
        result = scanner.scan()
        assert isinstance(result, pl.DataFrame)

    def test_scan_has_correct_columns(self, multi_threshold_data):
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds, n_boot=20, seed=0)
        df = scanner.scan()
        expected_cols = {
            "threshold", "B", "B_se", "B_ci_lower", "B_ci_upper",
            "p_value", "p_adjusted", "significant", "n_obs_in_window"
        }
        assert expected_cols.issubset(set(df.columns))

    def test_scan_has_correct_number_of_rows(self, multi_threshold_data):
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds, n_boot=20, seed=0)
        df = scanner.scan()
        assert len(df) == len(thresholds)

    def test_scan_sorted_by_p_value(self, multi_threshold_data):
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds, n_boot=30, seed=0)
        df = scanner.scan()
        p_vals = df["p_value"].to_list()
        assert p_vals == sorted(p_vals)

    def test_bunching_thresholds_detected(self, multi_threshold_data):
        """
        Data has bunching at 5000 and 10000. Both should have positive B.
        """
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds, n_boot=50, seed=0)
        df = scanner.scan()
        # B at 5000 and 10000 should be positive
        b_5k = df.filter(pl.col("threshold") == 5000.0)["B"][0]
        b_10k = df.filter(pl.col("threshold") == 10000.0)["B"][0]
        assert b_5k > 0
        assert b_10k > 0

    def test_no_bunching_threshold_small_B(self, multi_threshold_data):
        """7500 has no added bunching — B should be smaller."""
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds, n_boot=50, seed=0)
        df = scanner.scan()
        b_7500 = df.filter(pl.col("threshold") == 7500.0)["B"][0]
        b_5k = df.filter(pl.col("threshold") == 5000.0)["B"][0]
        # 7500 should have smaller B than 5000
        assert abs(b_7500) < b_5k

    def test_results_list_populated_after_scan(self, multi_threshold_data):
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds, n_boot=20, seed=0)
        scanner.scan()
        assert len(scanner.results) == len(thresholds)
        assert all(isinstance(r, ThresholdResult) for r in scanner.results)

    def test_significant_thresholds_method(self, multi_threshold_data):
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds, n_boot=50, seed=0)
        scanner.scan()
        sig = scanner.significant_thresholds()
        assert isinstance(sig, list)
        # Should contain 5000 and/or 10000 (the bunched thresholds)

    def test_p_adjusted_gte_p_value(self, multi_threshold_data):
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds, n_boot=30, seed=0)
        df = scanner.scan()
        # BH p-adjusted >= raw p-value for each row
        p = df["p_value"].to_numpy()
        p_adj = df["p_adjusted"].to_numpy()
        assert np.all(p_adj >= p - 1e-10)

    def test_significant_flag_consistent_with_p_adjusted(self, multi_threshold_data):
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds, fdr_level=0.1, n_boot=30, seed=0)
        df = scanner.scan()
        for row in df.iter_rows(named=True):
            expected_sig = row["p_adjusted"] < 0.1
            assert row["significant"] == expected_sig

    def test_single_threshold_bh(self, simple_bunching_data):
        """BH with one threshold = identity correction."""
        z, threshold = simple_bunching_data
        scanner = MultiThresholdScanner(z, thresholds=[threshold], n_boot=50, seed=0)
        df = scanner.scan()
        assert len(df) == 1
        # p_adjusted should equal p_value for single threshold
        assert df["p_value"][0] == pytest.approx(df["p_adjusted"][0], abs=1e-10)

    def test_notch_mode_scanner(self, multi_threshold_data):
        z, thresholds = multi_threshold_data
        scanner = MultiThresholdScanner(z, thresholds=thresholds[:2], notch=True, n_boot=20, seed=0)
        df = scanner.scan()
        assert len(df) == 2

    def test_weighted_scan(self, multi_threshold_data, rng):
        z, thresholds = multi_threshold_data
        weights = rng.uniform(0.5, 1.5, len(z))
        scanner = MultiThresholdScanner(z, thresholds=thresholds, weights=weights, n_boot=20, seed=0)
        df = scanner.scan()
        assert len(df) == len(thresholds)
