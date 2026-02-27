import numpy as np
import matplotlib.pyplot as plt


# Define the function
def f(x):
    return np.exp(-x ** 2)


# Analytical value (using scipy for comparison)
from scipy import integrate

analytical_value, _ = integrate.quad(f, 0, 1)

print(f"Analytical value (using scipy): {analytical_value:.10f}")

# Simple Monte Carlo Sampling
np.random.seed(42)

N_values = np.arange(100, 100001, 100)
I_estimates = []
error_estimates = []

for n in N_values:
    # Generate random samples uniformly in [0, 1]
    x = np.random.uniform(0, 1, n)

    # Evaluate function at random points
    fx = f(x)

    # Monte Carlo estimate: (b-a) × mean(f(x))
    # Here (b-a) = 1 - 0 = 1
    I_estimate = 1.0 * np.mean(fx)

    I_estimates.append(I_estimate)
    error_estimates.append(abs(I_estimate - analytical_value))

# ===== Plotting =====
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Integral estimate vs N
ax1.semilogx(N_values, I_estimates, linewidth=1)
ax1.axhline(y=analytical_value, color='r', linestyle='--', linewidth=2, label=f'True value = {analytical_value:.6f}')
ax1.set_xlabel('Number of MC steps (N)')
ax1.set_ylabel('Estimated Integral Value')
ax1.set_title('I = ∫₀¹ e^(-x²) dx Estimation')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Plot 2: Error vs N
ax2.loglog(N_values, error_estimates, linewidth=1, label='Actual error')
ax2.loglog(N_values, 1 / np.sqrt(N_values), '--', linewidth=2,
           color='orange', label='1/√N (theoretical)')
ax2.set_xlabel('Number of MC steps (N)')
ax2.set_ylabel('Absolute Error')
ax2.set_title('Error vs Sample Size')
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.show()

# ===== Print Results =====
print("\n" + "=" * 70)
print(f"{'N':<12} {'Estimate':<20} {'Error':<20}")
print("=" * 70)
sample_indices = [0, 99, 249, 499, 999]  # Show results at different N values
for i in sample_indices:
    print(f"{N_values[i]:<12} {I_estimates[i]:<20.10f} {error_estimates[i]:<20.10e}")
print("=" * 70)
print(f"Analytical value: {analytical_value:.10f}")
print(f"Final estimate (N={N_values[-1]}): {I_estimates[-1]:.10f}")
print(f"Final error: {error_estimates[-1]:.10e}")
print("=" * 70)