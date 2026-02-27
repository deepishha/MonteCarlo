
import numpy as np
from matplotlib import pyplot as plt

def function1(x):
    return np.sqrt(1-x**2)

analytical_value_of_pi = np.pi

N_values = np.arange(100,100001,100)

pi_estimates = []
error_estimates = []

for n in N_values:
    x = np.random.uniform(0,1,n)
    fx = function1(x)
    pi_estimate = 4* 1 * np.mean(fx)
    pi_estimates.append(pi_estimate)
    error_estimates.append(abs(pi_estimate - analytical_value_of_pi))

# #plot 1: pi estimate vs N
fig, ((ax1, ax2),(ax3,ax4)) = plt.subplots(2, 2)
#fig,(ax1,ax2) = plt.subplots(1,2)
ax1.semilogx(N_values, pi_estimates)
ax1.set_xlabel('No of Monte Carlo steps')
ax1.set_ylabel('Estimated value of pi')
ax1.set_title('pi = 4∫₀¹√(1-x²)dx Estimation')

#plot 2: error vs N
ax2.loglog(N_values, error_estimates)
ax2.set_xlabel('Number of MC steps (N)')
ax2.set_ylabel('Absolute Error')
ax2.set_title('Error vs Sample Size')


# Question 2: π = 4 × ∫₀¹ 1/(1+x²) dx

def function2(x):
    return 1 / (1 + x**2)

pi_estimates2 = []
error_estimates2 = []
for n in N_values:
    x = np.random.uniform(0, 1, n)
    fx = function2(x)
    pi_estimate2 = 4 * 1 * np.mean(fx)
    pi_estimates2.append(pi_estimate2)
    error_estimates2.append(abs(pi_estimate2 - analytical_value_of_pi))

# Plot 1: pi estimate vs N

ax3.semilogx(N_values, pi_estimates2, linewidth=1)
ax3.axhline(y=np.pi, color='r', linestyle='--', linewidth=2, label='True π')
ax3.set_xlabel('No of Monte Carlo steps')
ax3.set_ylabel('Estimated value of pi')
ax3.set_title('π = 4∫₀¹ 1/(1+x²) dx Estimation')
ax3.grid(True, alpha=0.3)
ax3.legend()

# Plot 2: error vs N
ax4.loglog(N_values, error_estimates2, linewidth=1, label='Actual error')
ax4.loglog(N_values, 1/np.sqrt(N_values), '--', linewidth=2,
           color='orange', label='1/√N (theoretical)')
ax4.set_xlabel('Number of MC steps (N)')
ax4.set_ylabel('Absolute Error')
ax4.set_title('Error vs Sample Size')
ax4.grid(True, alpha=0.3)
ax4.legend()

plt.tight_layout()

plt.show()
