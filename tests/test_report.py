"""
Tests for BunchingReport HTML report generation.
"""

import numpy as np
import pytest
from pathlib import Path

from insurance_bunching import BunchingEstimator, BunchingReport


@pytest.fixture
def single_result(rng):
    z = np.concatenate([rng.normal(5000, 800, 9000), [5000] * 1000])
    return BunchingEstimator(z, threshold=5000.0, n_boot=20, seed=0).fit()


@pytest.fixture
def multi_results(rng):
    z1 = np.concatenate([rng.normal(5000, 800, 9000), [5000] * 1000])
    z2 = np.concatenate([rng.normal(10000, 1500, 9000), [10000] * 1000])
    r1 = BunchingEstimator(z1, threshold=5000.0, n_boot=20, seed=0).fit()
    r2 = BunchingEstimator(z2, threshold=10000.0, n_boot=20, seed=1).fit()
    return [r1, r2]


class TestBunchingReportInstantiation:
    def test_basic_instantiation(self, single_result):
        report = BunchingReport(
            [single_result],
            title="Test Report",
            product_line="Motor",
        )
        assert report.title == "Test Report"

    def test_empty_results_raises(self):
        with pytest.raises(ValueError, match="empty"):
            BunchingReport([])

    def test_default_title(self, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        assert "Bunching" in report.title

    def test_analysis_date_set(self, single_result):
        report = BunchingReport(
            [single_result], product_line="Motor", analysis_date="2025-01-15"
        )
        assert report.analysis_date == "2025-01-15"

    def test_default_fdr_level(self, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        assert report.fdr_level == 0.05


class TestBunchingReportRender:
    def test_render_returns_string(self, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        html = report.render()
        assert isinstance(html, str)

    def test_render_is_valid_html(self, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        html = report.render()
        assert html.strip().lower().startswith("<!doctype html")
        assert "</html>" in html.lower()

    def test_render_contains_title(self, single_result):
        report = BunchingReport([single_result], title="My Test Report", product_line="Motor")
        html = report.render()
        assert "My Test Report" in html

    def test_render_contains_product_line(self, single_result):
        report = BunchingReport([single_result], product_line="UK Private Motor")
        html = report.render()
        assert "UK Private Motor" in html

    def test_render_contains_threshold(self, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        html = report.render()
        assert "5,000" in html

    def test_render_contains_B_value(self, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        html = report.render()
        b_str = f"{single_result.B:.4f}"
        assert b_str in html

    def test_render_contains_methodology(self, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        html = report.render()
        assert "Kleven" in html
        assert "counterfactual" in html.lower()

    def test_render_contains_fca_content(self, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        html = report.render()
        assert "Consumer Duty" in html

    def test_render_multi_results(self, multi_results):
        report = BunchingReport(multi_results, product_line="Motor")
        html = report.render()
        assert isinstance(html, str)
        assert "</html>" in html.lower()

    def test_render_multi_contains_bh_column(self, multi_results):
        report = BunchingReport(multi_results, product_line="Motor")
        html = report.render()
        assert "p-adj" in html or "BH" in html or "adjusted" in html.lower()

    def test_render_contains_embedded_plot(self, single_result):
        report = BunchingReport([single_result], product_line="Motor", include_plots=True)
        html = report.render()
        assert "data:image/png;base64," in html

    def test_render_no_plots_when_disabled(self, single_result):
        report = BunchingReport([single_result], product_line="Motor", include_plots=False)
        html = report.render()
        assert "data:image/png;base64," not in html

    def test_render_version_in_output(self, single_result):
        from insurance_bunching import __version__
        report = BunchingReport([single_result], product_line="Motor")
        html = report.render()
        assert __version__ in html

    def test_render_executive_summary_present(self, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        html = report.render()
        assert "Executive Summary" in html

    def test_render_significant_highlighted(self, single_result):
        """With strong bunching, 'Significant' badge should appear."""
        # Make a result with a very small p-value by hacking it
        import copy
        from dataclasses import replace
        fake_result = replace(single_result, p_value=0.001)
        report = BunchingReport([fake_result], product_line="Motor")
        html = report.render()
        assert "Significant" in html

    def test_render_not_significant_message(self, no_bunching_data, rng):
        z, threshold = no_bunching_data
        result = BunchingEstimator(z, threshold=threshold, n_boot=30, seed=0).fit()
        # Force a high p-value scenario
        from dataclasses import replace
        fake_result = replace(result, p_value=0.9, B=0.01, B_ci=(-0.1, 0.12))
        report = BunchingReport([fake_result], product_line="Motor")
        html = report.render()
        assert "Not significant" in html or "no threshold" in html.lower()


class TestBunchingReportSave:
    def test_save_creates_file(self, tmp_path, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        out = tmp_path / "test_report.html"
        saved = report.save(out)
        assert saved.exists()
        assert saved.stat().st_size > 1000  # not empty

    def test_save_returns_path(self, tmp_path, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        out = tmp_path / "report.html"
        result_path = report.save(out)
        assert result_path == out

    def test_save_content_matches_render(self, tmp_path, single_result):
        report = BunchingReport([single_result], product_line="Motor", include_plots=False)
        html = report.render()
        out = tmp_path / "report.html"
        report.save(out)
        saved_content = out.read_text(encoding="utf-8")
        assert html == saved_content

    def test_save_string_path(self, tmp_path, single_result):
        report = BunchingReport([single_result], product_line="Motor")
        out_str = str(tmp_path / "report.html")
        report.save(out_str)
        assert Path(out_str).exists()
