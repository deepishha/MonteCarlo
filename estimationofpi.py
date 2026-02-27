import numpy as np
import matplotlib.pyplot as plt

N_values = np.arange(100, 1000000001, 1000) # start,stop, step
pi_estimates = []
error = []

for n in N_values:
    x = np.random.uniform(0, 1, n)
    y = np.random.uniform(0, 1, n)
    nc = np.sum(x**2 + y**2 <= 1)
    pi_est = (nc / n) * 4
    pi_estimates.append(pi_est)
    error.append(pi_est - np.pi)

fig, (p1, p2) = plt.subplots(1, 2, figsize=(14, 5))

p1.plot(N_values, pi_estimates)
p1.axhline(y=np.pi, color='r',  label='True π')
p1.set_xlabel('Number of MC steps (N)')
p1.set_ylabel('π estimate')
p1.set_title('π Estimation vs Monte Carlo Steps')
p1.grid(True, alpha=0.3)
p1.legend()

p2.plot(N_values, error, color='orange')
p2.axhline(y=0, color='blue',label='True Error')
p2.set_xlabel('Number of MC steps (N)')
p2.set_ylabel('Error')
p2.set_title('Error vs Monte Carlo Steps')
p2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

#hw: interpret these graphs
# you estimate pi by other integration. also, and compare errors in each case


# understand the problem (Formula)
# write algorithm to code
# Plot the result and analyze them

