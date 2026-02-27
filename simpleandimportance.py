
import numpy as np
import scipy.integrate as integrate
import matplotlib.pyplot as plt

def func1(x):
    return np.exp(-x**2)

calculated_value = integrate.quad(func1, 0, 1)

nvalues = np.arange(1,1000,10)

i_estimates = []
error_estimates = []

for n in nvalues:
    x= np.random.uniform(0,1,n)
    fx = func1(x)
    i_estimate = 1.0 * np.mean(fx)
    i_estimates.append(i_estimate)
    error_estimates.append(abs(fx - i_estimate))

#plotting n MC steps and integral estimate

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Integral estimate vs N
ax1.semilogx(nvalues, i_estimates, linewidth=1)
ax1.set_xlabel('Number of MC steps (N)')
ax1.set_ylabel('Estimated Integral Value')
ax1.set_title('I = ∫₀¹ e^(-x²) dx Estimation')
#ax1.grid(True, alpha=0.3)
ax1.legend()

# plotting error vs n




plt.show()

