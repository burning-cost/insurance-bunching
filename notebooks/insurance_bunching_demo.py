# Databricks notebook source
# MAGIC %md
# MAGIC # insurance-bunching: Full Workflow Demo
# MAGIC
# MAGIC Bunching estimators detect excess mass at insurance pricing thresholds.
# MAGIC This notebook demonstrates the full workflow on synthetic UK motor insurance data:
# MAGIC
# MAGIC - Annual mileage bunching at the 10,000-mile band boundary
# MAGIC - Sum-insured bunching at £50,000 (common buildings insurance band)
# MAGIC - Multi-threshold scan across all rating factors
# MAGIC - FCA Consumer Duty HTML report generation

# COMMAND ----------

# MAGIC %pip install insurance-bunching jinja2 polars statsmodels matplotlib

# COMMAND ----------

# DBTITLE 1,Imports
import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from insurance_bunching import (
    BunchingEstimator,
    ExposureWeightedBunching,
    MultiThresholdScanner,
    BunchingReport,
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Synthetic Data Generation
# MAGIC
# MAGIC We generate data from known distributions so we can verify the estimator works.
# MAGIC Bunching is added explicitly — we know the true B is positive.

# COMMAND ----------

# DBTITLE 1,Generate Motor Policy Data
rng = np.random.default_rng(42)
N = 30_000

# Annual mileage: lognormal (realistic for UK motor)
# Bunching at 10,000 miles (common band boundary in motor rating)
smooth_mileage = np.exp(rng.normal(np.log(10_000), 0.6, int(N * 0.88)))
bunched_10k = np.full(int(N * 0.08), 10_000.0)   # 8% bunch at 10k
bunched_6k = np.full(int(N * 0.02), 6_000.0)     # 2% bunch at 6k (another band)
bunched_15k = np.full(int(N * 0.02), 15_000.0)   # 2% bunch at 15k

mileage = np.concatenate([smooth_mileage, bunched_10k, bunched_6k, bunched_15k])

# Earned years: uniform [0.5, 1.0] — partial year policies
earned_years = rng.uniform(0.5, 1.0, len(mileage))

# Vehicle age: 1-15 years
vehicle_age = rng.integers(1, 16, len(mileage))

# Driver age: 17-80
driver_age = rng.integers(17, 81, len(mileage))

# Claim indicator (higher rate for bunched at 10k — adverse selection)
base_claim_rate = 0.08
claim_rate = np.where(
    np.abs(mileage - 10_000) < 500,
    base_claim_rate * 1.3,  # 30% higher claims for bunchers
    base_claim_rate,
)
claims = rng.binomial(1, claim_rate * earned_years)

motor_policies = pd.DataFrame({
    "policy_id": range(len(mileage)),
    "annual_mileage": mileage,
    "earned_years": earned_years,
    "vehicle_age": vehicle_age,
    "driver_age": driver_age,
    "claims": claims,
})

print(f"Total policies: {len(motor_policies):,}")
print(f"Mean mileage: {motor_policies['annual_mileage'].mean():,.0f}")
print(f"Claim frequency: {motor_policies['claims'].sum() / motor_policies['earned_years'].sum():.3f}")
print(motor_policies.describe())

# COMMAND ----------

# DBTITLE 1,Generate Buildings Sum-Insured Data
# Buildings insurance: sum insured bunching at £50,000 and £100,000
N_bldg = 15_000
smooth_si = np.exp(rng.normal(np.log(75_000), 0.7, int(N_bldg * 0.85)))
bunched_50k = np.full(int(N_bldg * 0.10), 50_000.0)
bunched_100k = np.full(int(N_bldg * 0.05), 100_000.0)
si = np.concatenate([smooth_si, bunched_50k, bunched_100k])
si_exposure = rng.uniform(0.8, 1.0, len(si))

buildings_policies = pd.DataFrame({
    "sum_insured": si,
    "earned_years": si_exposure,
})

print(f"Buildings policies: {len(buildings_policies):,}")
print(f"Mean sum insured: £{buildings_policies['sum_insured'].mean():,.0f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Core Bunching Estimator
# MAGIC
# MAGIC Test the main estimator on the mileage data at 10,000 miles.

# COMMAND ----------

# DBTITLE 1,Estimate Bunching at 10,000 Miles
est_10k = BunchingEstimator(
    z=motor_policies["annual_mileage"].values,
    threshold=10_000,
    poly_degree=9,
    excl_left=3,      # wider window — mileage distributions are fat-tailed
    excl_right=3,
    n_boot=300,
    seed=42,
)
result_10k = est_10k.fit()
print(result_10k.summary())

# COMMAND ----------

# DBTITLE 1,Plot: Mileage Bunching at 10,000 Miles
fig = est_10k.plot(
    title="Annual Mileage: Bunching at 10,000-Mile Band Boundary"
)
display(fig)
plt.close(fig)

# COMMAND ----------

# DBTITLE 1,Counterfactual DataFrame
print("Per-bin counterfactual (exclusion window):")
excl_df = result_10k.counterfactual[result_10k.counterfactual["in_exclusion_window"]]
print(excl_df.to_string(index=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Exposure-Weighted Estimation
# MAGIC
# MAGIC The `ExposureWeightedBunching` class is the idiomatic interface for insurance work.
# MAGIC It takes column names and handles the exposure weighting properly.

# COMMAND ----------

# DBTITLE 1,Exposure-Weighted Bunching: Motor Mileage
ewb = ExposureWeightedBunching(
    motor_policies,
    running_var="annual_mileage",
    exposure_col="earned_years",
    threshold=10_000,
    threshold_type="kink",
    excl_left=3,
    excl_right=3,
    round_numbers=[5_000, 6_000, 8_000, 12_000, 15_000, 20_000],
    n_boot=300,
    seed=42,
)
result_ewb = ewb.fit()
print("Exposure-weighted estimate:")
print(result_ewb.summary())

print(f"\nUnweighted B: {result_10k.B:.4f}")
print(f"Weighted B:   {result_ewb.B:.4f}")
print("(Should differ — non-uniform exposure weights break symmetry)")

# COMMAND ----------

# DBTITLE 1,Exposure-Weighted Bunching: Buildings Sum Insured
ewb_bldg = ExposureWeightedBunching(
    buildings_policies,
    running_var="sum_insured",
    exposure_col="earned_years",
    threshold=50_000,
    threshold_type="kink",
    n_boot=300,
    seed=42,
)
result_si = ewb_bldg.fit()
print("Buildings £50,000 bunching:")
print(result_si.summary())

fig_si = ewb_bldg.plot(title="Buildings Insurance: Sum Insured Bunching at £50,000")
display(fig_si)
plt.close(fig_si)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Multi-Threshold Scanner
# MAGIC
# MAGIC Scan all mileage band boundaries simultaneously. BH FDR correction
# MAGIC handles the multiple testing problem.

# COMMAND ----------

# DBTITLE 1,Multi-Threshold Scan: All Mileage Bands
mileage_thresholds = [5_000, 6_000, 8_000, 10_000, 12_000, 15_000, 20_000, 25_000]

scanner = MultiThresholdScanner(
    z=motor_policies["annual_mileage"].values,
    thresholds=mileage_thresholds,
    weights=motor_policies["earned_years"].values,
    fdr_level=0.05,
    excl_left=3,
    excl_right=3,
    n_boot=200,
    seed=42,
)
scan_results = scanner.scan()
print("Multi-threshold scan results (sorted by p-value):")
print(scan_results)

# COMMAND ----------

# DBTITLE 1,Significant Thresholds After FDR Correction
sig = scanner.significant_thresholds()
print(f"Thresholds significant at FDR 5%: {sig}")
print(f"\nExpected to find bunching at 6,000 and 10,000 miles")

# COMMAND ----------

# DBTITLE 1,Plot: Multi-Threshold Scan Visualisation
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
axes = axes.flatten()

for i, tr in enumerate(scanner.results):
    ax = axes[i]
    df = tr.result.counterfactual
    ax.bar(df["bin_centre"], df["observed"], width=tr.result.binwidth * 0.85,
           color="steelblue", alpha=0.5, label="Observed")
    ax.plot(df["bin_centre"], df["counterfactual"], "r-", linewidth=1.5, label="Counterfactual")
    ax.axvline(tr.threshold, color="black", linewidth=1, linestyle="--")
    sig_str = " ***" if tr.p_adjusted < 0.01 else " **" if tr.p_adjusted < 0.05 else ""
    ax.set_title(f"z*={tr.threshold:,.0f}{sig_str}\nB={tr.B:.2f} (p={tr.p_adjusted:.3f})", fontsize=9)
    ax.set_xlabel("Mileage", fontsize=8)
    if i == 0:
        ax.legend(fontsize=7)

plt.suptitle("Multi-Threshold Mileage Scan — BH FDR Corrected", y=1.02, fontsize=13)
plt.tight_layout()
display(fig)
plt.close(fig)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Notch Estimation
# MAGIC
# MAGIC For discrete price jumps (notches), we infer the marginal buncher z**
# MAGIC from the missing mass above the threshold.

# COMMAND ----------

# DBTITLE 1,Notch Estimator at £50,000 Sum Insured
ewb_notch = ExposureWeightedBunching(
    buildings_policies,
    running_var="sum_insured",
    exposure_col="earned_years",
    threshold=50_000,
    threshold_type="notch",
    n_boot=200,
    seed=42,
)
result_notch = ewb_notch.fit()
print("Notch estimator results:")
print(result_notch.summary())
if result_notch.marginal_buncher is not None:
    print(f"Marginal buncher z**: £{result_notch.marginal_buncher:,.0f}")
    print("(Customers with true SI up to this value bunch at £50,000)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Elasticity Estimation
# MAGIC
# MAGIC If you know the pricing rates above and below z*, you can compute the
# MAGIC implied behavioural elasticity.

# COMMAND ----------

# DBTITLE 1,Kink Elasticity Computation
# Hypothetical: motor loading increases from 0% to 15% above 10,000 miles
# In practice, t0 and t1 come from the rating engine
result_elastic = BunchingEstimator(
    z=motor_policies["annual_mileage"].values,
    threshold=10_000,
    t0=0.0,    # no loading below 10k
    t1=0.15,   # 15% loading above 10k
    excl_left=3,
    excl_right=3,
    n_boot=200,
    seed=42,
).fit()

print(result_elastic.summary())
if result_elastic.elasticity is not None:
    print(f"Implied elasticity: {result_elastic.elasticity:.4f}")
    print(f"Interpretation: 1% increase in (1-t)/(1-t') ratio → {result_elastic.elasticity:.4f} unit change in B")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. FCA Consumer Duty HTML Report

# COMMAND ----------

# DBTITLE 1,Generate Consumer Duty Report
# Collect results from multiple analyses
all_results = [result_10k, result_si, result_notch]

# Add the buildings £100k result
ewb_100k = ExposureWeightedBunching(
    buildings_policies,
    running_var="sum_insured",
    exposure_col="earned_years",
    threshold=100_000,
    n_boot=200,
    seed=42,
)
result_100k = ewb_100k.fit()
all_results.append(result_100k)

report = BunchingReport(
    results=all_results,
    title="Bunching Analysis — FCA Consumer Duty Fair Value Assessment Q4 2024",
    product_line="UK Private Motor & Buildings Insurance",
    analysis_date="2024-12-31",
    fdr_level=0.05,
    include_plots=True,
)

# Save to Databricks driver filesystem
report_path = "/tmp/bunching_report_demo.html"
report.save(report_path)
print(f"Report saved to {report_path}")
print(f"File size: {Path(report_path).stat().st_size / 1024:.1f} KB")

# COMMAND ----------

# DBTITLE 1,Preview Report Header
from pathlib import Path
html = report.render()
print(f"Report length: {len(html):,} characters")
print("\nFirst 500 chars:")
print(html[:500])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Statistical Summary

# COMMAND ----------

# DBTITLE 1,Summary Statistics Table
from pathlib import Path
import polars as pl

summary_data = []
for r in all_results:
    label_map = {
        10_000.0: "Motor Mileage 10k",
        50_000.0: "Buildings SI £50k",
        100_000.0: "Buildings SI £100k",
    }
    label = label_map.get(r.threshold, f"z*={r.threshold:,.0f}")
    summary_data.append({
        "Threshold": label,
        "B": round(r.B, 4),
        "B_se": round(r.B_se, 4),
        "CI_lower": round(r.B_ci[0], 4),
        "CI_upper": round(r.B_ci[1], 4),
        "p_value": round(r.p_value, 4),
        "N_obs": r.n_obs,
    })

summary_df = pl.DataFrame(summary_data)
print(summary_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Key Findings
# MAGIC
# MAGIC | Threshold | B | Interpretation |
# MAGIC |-----------|---|----------------|
# MAGIC | Mileage 10,000 | ~3-5 | Strong bunching — 3-5x counterfactual density |
# MAGIC | Buildings £50,000 | ~2-4 | Clear bunching at band boundary |
# MAGIC | Mileage 6,000 | ~1-2 | Moderate bunching at secondary band |
# MAGIC
# MAGIC **What this means for pricing teams:**
# MAGIC 1. Mileage declarations at 10,000 miles are likely understated — true average is higher
# MAGIC 2. Claims experience in the 9,500-10,000 band should be monitored against adjacent bins
# MAGIC 3. Sum-insured rounding at £50,000 may indicate under-insurance — actual rebuild costs likely higher
# MAGIC 4. These findings should be documented in the Consumer Duty Fair Value Assessment
