import numpy as np
import pandas as pd
from src.data_pipeline import fetch_gold_data, preprocess_data
from src.sampler_mh import run_mh_sampler
from src.comparision import run_pelt_comparison
# Updated imports to match the new complete plots code
from src.plots import (
    plot_figure_1_regimes,
    plot_figure_2_posterior,
    plot_figure_3_trace,
    plot_figure_4_acf
)


def main():
    print("--- Phase 1: Data Collection & Preprocessing ---")
    # O1: Collect Nepal Gold Price Data (2014-2024)
    raw_df = fetch_gold_data(start="2014-01-01", end="2024-01-01")
    df = preprocess_data(raw_df)

    # We need both the values for the math and the index for the plots
    data_series = df['Price_NPR'].values
    dates = df.index
    print(f"Data loaded: {len(data_series)} trading days.")

    print("\n--- Phase 2: Bayesian MCMC Inference ---")
    # O2: Implement MH sampler with 20,000 iterations for convergence
    iterations = 20000
    mcmc_samples = run_mh_sampler(data_series, iterations=iterations)

    # O4: Post-processing & Burn-in
    burn_in = int(0.25 * iterations)
    clean_samples = mcmc_samples[burn_in:]
    inferred_break_idx = int(np.mean(clean_samples))
    print(f"MCMC detected regime shift at index: {inferred_break_idx}")

    print("\n--- Phase 3: Baseline Comparison (PELT) ---")
    # O5: Compare against PELT baseline
    pelt_results = run_pelt_comparison(data_series)
    print(f"PELT detected {len(pelt_results) - 1} change-points.")

    print("\n--- Phase 4: Generating Thesis Figures ---")
    # Figure 1: Fixed visibility issue by passing dates and using vertical lines
    plot_figure_1_regimes(dates, data_series, clean_samples, pelt_results)

    # Figure 2: Posterior Distribution (Key MCMC output)
    plot_figure_2_posterior(clean_samples)

    # Figure 3: Trace plots (Checking for 'fuzzy caterpillar' convergence)
    plot_figure_3_trace(clean_samples)

    # Figure 4: Autocorrelation (Checking chain efficiency)
    plot_figure_4_acf(clean_samples)

    # Table 2: Economic Interpretation
    break_date = df.index[inferred_break_idx]
    print(f"\nSUCCESS: Key transition point identified at {break_date.date()}")
    print("Interpretation: This point marks the structural shift in the Nepal gold market.")


if __name__ == "__main__":
    main()