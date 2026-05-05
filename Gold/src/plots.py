import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.tsaplots import plot_acf


def plot_figure_1_regimes(dates, prices, m_samples, pelt_bkps, title="Figure 1: Nepal Gold Price Regimes"):
    """
    Plots the price series with vertical lines and shaded regimes.
    Addresses visibility by using alpha and correct orientation.
    """
    plt.figure(figsize=(14, 7))
    plt.plot(dates, prices, label="Gold Price (NPR/Tola)", color='skyblue', alpha=0.8)

    # 1. Inferred MCMC Change-point (Mean of posterior)
    mcmc_idx = int(np.mean(m_samples))
    plt.axvline(dates[mcmc_idx], color='red', linewidth=2.5, label="MCMC Regime Shift")

    # 2. PELT Baselines (Dashed Vertical Lines)
    for i, b_idx in enumerate(pelt_bkps[:-1]):
        label = "PELT Baselines" if i == 0 else ""
        plt.axvline(dates[b_idx], color='navy', linestyle='--', alpha=0.4, label=label)

    # Shade Regimes
    plt.axvspan(dates[0], dates[mcmc_idx], alpha=0.1, color='gray', label="Regime 1")
    plt.axvspan(dates[mcmc_idx], dates[-1], alpha=0.1, color='orange', label="Regime 2")

    plt.title(title)
    plt.ylabel("NPR")
    plt.legend(loc='upper left')
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_figure_2_posterior(m_samples):
    """
    Posterior distribution of the break point index.
    Shows the 'concentration' of probability around the true break.
    """
    plt.figure(figsize=(10, 5))
    plt.hist(m_samples, bins=50, color='forestgreen', alpha=0.7, density=True)
    plt.title("Figure 2: Posterior Distribution of Break Point Index")
    plt.xlabel("Day Index")
    plt.ylabel("Probability Density")
    plt.show()


def plot_figure_3_trace(m_samples):
    """
    Trace plot to check for 'fuzzy caterpillar' convergence.
    """
    plt.figure(figsize=(12, 4))
    plt.plot(m_samples, color='purple', alpha=0.6, linewidth=0.5)
    plt.title("Figure 3: Trace Plot of Change-Point Location")
    plt.xlabel("Iteration (Post-Burn-in)")
    plt.ylabel("Index Value")
    plt.show()


def plot_figure_4_acf(m_samples):
    """
    ACF plot to show decay of correlation in the Markov chain.
    """
    fig, ax = plt.subplots(figsize=(10, 5))
    plot_acf(m_samples, lags=50, ax=ax)
    ax.set_title("Figure 4: Autocorrelation of MCMC Chain")
    plt.show()


def plot_error_vs_iteration(m_samples, true_break_idx):
    """
    Plots |detected - true| vs iteration for synthetic data validation.
    """
    errors = np.abs(m_samples - true_break_idx)
    plt.figure(figsize=(10, 4))
    plt.plot(errors, color='crimson', alpha=0.8)
    plt.title("Error Metric: |Detected - True Break| vs Iteration")
    plt.ylabel("Absolute Error")
    plt.xlabel("Iteration")
    plt.show()