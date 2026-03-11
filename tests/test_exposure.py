"""
Tests for ExposureWeightedBunching.
"""

import numpy as np
import pandas as pd
import pytest

from insurance_bunching import ExposureWeightedBunching, BunchingResult


class TestExposureWeightedBunchingInstantiation:
    def test_basic_instantiation(self, policy_dataframe):
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            exposure_col="earned_years",
            threshold=10_000.0,
            n_boot=10,
        )
        assert ewb.threshold == 10_000.0

    def test_missing_running_var_raises(self, policy_dataframe):
        with pytest.raises(ValueError, match="running_var"):
            ExposureWeightedBunching(
                policy_dataframe,
                running_var="nonexistent_col",
                threshold=10_000.0,
            )

    def test_missing_exposure_col_raises(self, policy_dataframe):
        with pytest.raises(ValueError, match="exposure_col"):
            ExposureWeightedBunching(
                policy_dataframe,
                running_var="mileage",
                exposure_col="nonexistent_col",
                threshold=10_000.0,
            )

    def test_no_exposure_col_accepted(self, policy_dataframe):
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            threshold=10_000.0,
            n_boot=10,
        )
        assert ewb.exposure_col is None

    def test_kink_threshold_type(self, policy_dataframe):
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            threshold=10_000.0,
            threshold_type="kink",
            n_boot=10,
        )
        assert ewb.threshold_type == "kink"

    def test_notch_threshold_type(self, policy_dataframe):
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            threshold=10_000.0,
            threshold_type="notch",
            n_boot=10,
        )
        assert ewb.threshold_type == "notch"


class TestExposureWeightedBunchingFit:
    def test_fit_returns_bunching_result(self, policy_dataframe):
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            exposure_col="earned_years",
            threshold=10_000.0,
            n_boot=20,
            seed=0,
        )
        result = ewb.fit()
        assert isinstance(result, BunchingResult)

    def test_detects_bunching_at_threshold(self, policy_dataframe):
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            exposure_col="earned_years",
            threshold=10_000.0,
            n_boot=50,
            seed=0,
        )
        result = ewb.fit()
        assert result.B > 0

    def test_result_property_after_fit(self, policy_dataframe):
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            threshold=10_000.0,
            n_boot=10,
            seed=0,
        )
        assert ewb.result is None
        ewb.fit()
        assert ewb.result is not None

    def test_no_exposure_fit_works(self, policy_dataframe):
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            threshold=10_000.0,
            n_boot=20,
            seed=0,
        )
        result = ewb.fit()
        assert isinstance(result, BunchingResult)

    def test_plot_before_fit_raises(self, policy_dataframe):
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            threshold=10_000.0,
            n_boot=10,
        )
        with pytest.raises(RuntimeError, match="fit()"):
            ewb.plot()

    def test_plot_after_fit_returns_figure(self, policy_dataframe):
        import matplotlib.figure
        import matplotlib.pyplot as plt
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            threshold=10_000.0,
            n_boot=10,
            seed=0,
        )
        ewb.fit()
        fig = ewb.plot()
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close("all")

    def test_notch_mode_via_wrapper(self, policy_dataframe):
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            threshold=10_000.0,
            threshold_type="notch",
            n_boot=20,
            seed=0,
        )
        result = ewb.fit()
        assert isinstance(result, BunchingResult)

    def test_round_numbers_passed_through(self, policy_dataframe):
        ewb = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            threshold=10_000.0,
            round_numbers=[5_000.0, 15_000.0],
            n_boot=20,
            seed=0,
        )
        result = ewb.fit()
        assert np.isfinite(result.B)

    def test_nulls_dropped_from_running_var(self, rng):
        """Null mileage values should be silently dropped."""
        mileage = np.concatenate([
            rng.normal(10_000, 2000, 900),
            np.full(100, 10_000.0),
            [np.nan] * 50,
        ])
        df = pd.DataFrame({
            "mileage": mileage,
            "earned_years": rng.uniform(0.5, 1.0, len(mileage)),
        })
        ewb = ExposureWeightedBunching(df, running_var="mileage", threshold=10_000.0, n_boot=10, seed=0)
        result = ewb.fit()
        assert result.n_obs == 1000  # 50 nulls dropped

    def test_warns_on_negative_exposure(self, rng):
        """Negative exposure weights should trigger a UserWarning."""
        z = rng.normal(100, 10, 500)
        weights = np.ones(500)
        weights[0] = -1.0
        df = pd.DataFrame({"z": z, "w": weights})
        ewb = ExposureWeightedBunching(df, running_var="z", exposure_col="w", threshold=100.0, n_boot=10)
        with pytest.warns(UserWarning, match="exposure weights"):
            ewb.fit()

    def test_weighted_differs_from_unweighted(self, policy_dataframe):
        """Weighted and unweighted should give different B estimates."""
        ewb_w = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            exposure_col="earned_years",
            threshold=10_000.0,
            n_boot=30,
            seed=0,
        )
        ewb_uw = ExposureWeightedBunching(
            policy_dataframe,
            running_var="mileage",
            threshold=10_000.0,
            n_boot=30,
            seed=0,
        )
        r_w = ewb_w.fit()
        r_uw = ewb_uw.fit()
        assert abs(r_w.B - r_uw.B) > 1e-6
