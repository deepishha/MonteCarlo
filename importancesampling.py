import numpy as np
import scipy.integrate as integrate
import matplotlib.pyplot as plt


def func1(x):
    return np.exp(-x ** 2)

# Analytical value
calculated_value, _ = integrate.quad(func1, 0, 1)
print(f"Analytical value: {calculated_value:.10f}")

nvalues = np.arange(100, 100001, 100)

# Storage for both methods
simple_estimates = []
simple_errors = []

importance_estimates = []
importance_errors = []


# Importance sampling parameters (Beta distribution)
def sample_beta(n):
    return np.random.beta(2, 2, n)


def pdf_beta(x):
    return 6 * x * (1 - x)


np.random.seed(42)  # For reproducibility

for n in nvalues:
    # ===== METHOD 1: SIMPLE SAMPLING (Uniform) =====
    x_simple = np.random.uniform(0, 1, n)
    fx_simple = func1(x_simple)
    simple_estimate = 1.0 * np.mean(fx_simple)
    simple_estimates.append(simple_estimate)
    simple_errors.append(abs(simple_estimate - calculated_value))

    # ===== METHOD 2: IMPORTANCE SAMPLING (Beta) =====
    x_importance = sample_beta(n)
    fx_importance = func1(x_importance)
    gx_importance = pdf_beta(x_importance)

    # Calculate weights: w = f(x) / g(x)
    weights = fx_importance / gx_importance
    importance_estimate = np.mean(weights)
    importance_estimates.append(importance_estimate)
    importance_errors.append(abs(importance_estimate - calculated_value))

# ===== PLOTTING: 2 ROWS x 2 COLUMNS =====
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))

# ===== ROW 1: SIMPLE SAMPLING =====

# Plot 1: Simple Sampling - Estimate vs N
ax1.semilogx(nvalues, simple_estimates, linewidth=1, color='blue', label='Simple MC')
ax1.axhline(y=calculated_value, color='r', linestyle='--', linewidth=2,
            label=f'True value = {calculated_value:.6f}')
ax1.set_xlabel('Number of MC steps (N)')
ax1.set_ylabel('Estimated Integral Value')
ax1.set_title('Simple Sampling: I = ∫₀¹ e^(-x²) dx')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Plot 2: Simple Sampling - Error vs N
ax2.loglog(nvalues, simple_errors, linewidth=1, color='blue', label='Simple MC error')
ax2.loglog(nvalues, 1 / np.sqrt(nvalues), '--', linewidth=2,
           color='orange', label='1/√N (theoretical)')
ax2.set_xlabel('Number of MC steps (N)')
ax2.set_ylabel('Absolute Error')
ax2.set_title('Simple Sampling: Error vs N')
ax2.grid(True, alpha=0.3)
ax2.legend()

# ===== ROW 2: IMPORTANCE SAMPLING =====

# Plot 3: Importance Sampling - Estimate vs N
ax3.semilogx(nvalues, importance_estimates, linewidth=1, color='green', label='Importance Sampling')
ax3.axhline(y=calculated_value, color='r', linestyle='--', linewidth=2,
            label=f'True value = {calculated_value:.6f}')
ax3.set_xlabel('Number of MC steps (N)')
ax3.set_ylabel('Estimated Integral Value')
ax3.set_title('Importance Sampling (Beta): I = ∫₀¹ e^(-x²) dx')
ax3.grid(True, alpha=0.3)
ax3.legend()

# Plot 4: Importance Sampling - Error vs N
ax4.loglog(nvalues, importance_errors, linewidth=1, color='green', label='Importance error')
ax4.loglog(nvalues, 1 / np.sqrt(nvalues), '--', linewidth=2,
           color='orange', label='1/√N (theoretical)')
ax4.set_xlabel('Number of MC steps (N)')
ax4.set_ylabel('Absolute Error')
ax4.set_title('Importance Sampling: Error vs N')
ax4.grid(True, alpha=0.3)
ax4.legend()

plt.tight_layout()
plt.show()

# ===== COMPARISON PLOT =====
fig2, (ax5, ax6) = plt.subplots(1, 2, figsize=(14, 5))

# Comparison 1: Both estimates
ax5.semilogx(nvalues, simple_estimates, linewidth=1, color='blue', label='Simple Sampling')
ax5.semilogx(nvalues, importance_estimates, linewidth=1, color='green', label='Importance Sampling')
ax5.axhline(y=calculated_value, color='r', linestyle='--', linewidth=2,
            label=f'True value = {calculated_value:.6f}')
ax5.set_xlabel('Number of MC steps (N)')
ax5.set_ylabel('Estimated Integral Value')
ax5.set_title('Comparison: Both Methods')
ax5.grid(True, alpha=0.3)
ax5.legend()

# Comparison 2: Both errors
ax6.loglog(nvalues, simple_errors, linewidth=2, color='blue', label='Simple Sampling', marker='o', markersize=3)
ax6.loglog(nvalues, importance_errors, linewidth=2, color='green', label='Importance Sampling', marker='s',
           markersize=3)
ax6.loglog(nvalues, 1 / np.sqrt(nvalues), '--', linewidth=2,
           color='orange', label='1/√N (theoretical)')
ax6.set_xlabel('Number of MC steps (N)')
ax6.set_ylabel('Absolute Error')
ax6.set_title('Error Comparison (Lower is Better)')
ax6.grid(True, alpha=0.3)
ax6.legend()

plt.tight_layout()
plt.show()
#
# # ===== PRINT COMPARISON TABLE =====
# print("\n" + "=" * 80)
# print(f"{'N':<12} {'Method':<20} {'Estimate':<18} {'Error':<18}")
# print("=" * 80)
# sample_indices = [0, 99, 249, 499, 999]  # Show at specific N values
# for i in sample_indices:
#     n = nvalues[i]
#     print(f"{n:<12} {'Simple Sampling':<20} {simple_estimates[i]:<18.10f} {simple_errors[i]:<18.10e}")
#     print(f"{n:<12} {'Importance Sampling':<20} {importance_estimates[i]:<18.10f} {importance_errors[i]:<18.10e}")
#     print("-" * 80)
#
# print("=" * 80)
# print(f"\nFinal Results at N={nvalues[-1]}:")
# print(f"Simple Sampling:      Estimate = {simple_estimates[-1]:.10f}, Error = {simple_errors[-1]:.10e}")
# print(f"Importance Sampling:  Estimate = {importance_estimates[-1]:.10f}, Error = {importance_errors[-1]:.10e}")
# print(f"True value:           {calculated_value:.10f}")
# print("=" * 80)
#
# # Calculate variance reduction
# variance_ratio = np.var(simple_errors) / np.var(importance_errors)