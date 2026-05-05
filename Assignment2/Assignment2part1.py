import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def gibbs_sampler(n_iter, mu, sigma1, sigma2, rho, start_pos=(0, 0)):
    # Storage for samples
    samples = np.zeros((n_iter, 2))
    x1, x2 = start_pos

    # Pre-calculate constants for efficiency
    std_cond1 = np.sqrt(sigma1**2 * (1 - rho**2))
    std_cond2 = np.sqrt(sigma2**2 * (1 - rho**2))

    for i in range(n_iter):
        # Sample X1 | X2
        mean_cond1 = mu[0] + rho * (sigma1 / sigma2) * (x2 - mu[1])
        x1 = np.random.normal(mean_cond1, std_cond1)

        # Sample X2 | X1
        mean_cond2 = mu[1] + rho * (sigma2 / sigma1) * (x1 - mu[0])
        x2 = np.random.normal(mean_cond2, std_cond2)

        samples[i] = [x1, x2]

    return samples

# Parameters
n_iterations = 5000
mu_vec = [0, 0]
s1, s2 = 1, 1
correlation = 0.8  # High correlation makes convergence interesting

# Generate Samples
samples = gibbs_sampler(n_iterations, mu_vec, s1, s2, correlation)

# Visualization
plt.figure(figsize=(12, 5))

# Plot 1: Trace plot for convergence
plt.subplot(1, 2, 1)
plt.plot(samples[:200, 0], label='X1')
plt.title("Trace Plot (First 200 iterations)")
plt.xlabel("Iteration")
plt.ylabel("Value")
plt.legend()

# Plot 2: Joint Distribution
plt.subplot(1, 2, 2)
sns.kdeplot(x=samples[:, 0], y=samples[:, 1], cmap="Blues", fill=True)
plt.scatter(samples[:100, 0], samples[:100, 1], color='red', s=5, alpha=0.3, label='Path')
plt.title("Sampled Density & Gibbs Path")
plt.tight_layout()
plt.show()