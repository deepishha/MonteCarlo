import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)          # reproducibility
n_samples = 10000           # number of iterations

# ── Single Gibbs — broken chain ───────────────────────────────────────────
def single_gibbs(n_iter):
    x = np.random.uniform(-2, 2) # pick a random starting x — never changes again
    y_vals = []
    for _ in range(n_iter):
        y_vals.append(x**2)       # y = x² always — x is frozen, y stuck at one value
    return y_vals

# ── Reparametrized Gibbs — proper sampling ────────────────────────────────
def reparam_gibbs(n_iter):
    y_vals = []
    for _ in range(n_iter):
        u = np.random.uniform(0, 1)   # sample u ~ Uniform(0,1)
        x = 2*u - 1                   # transform to x in (-1, 1)
        v = np.random.uniform(0, 1)   # sample v ~ Uniform(0,1) independently
        y = (2*v - 1) * x             # transform to y — spread around x, can be +ve or -ve
        y_vals.append(y)              # store y
    return y_vals

# ── Run both samplers ─────────────────────────────────────────────────────
y_chain   = single_gibbs(10000)    # stuck chain — all values identical
y_reparam = reparam_gibbs(10000)   # free chain  — values spread across full range

# ── Plots ──────────────────────────────────────────────────────────────────
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)                              # left plot
plt.hist(y_chain, bins=30, color='salmon', edgecolor='black')
plt.title("Single Gibbs Chain\nStuck at one value!")
plt.xlabel("Value of Y")                          # single spike — bottleneck visible

plt.subplot(1, 2, 2)                              # right plot
plt.hist(y_reparam, bins=50, color='mediumseagreen', edgecolor='black', density=True)
plt.title("Reparametrized Gibbs\nY = (2V-1)*X  — no bottleneck")
plt.xlabel("Value of Y")                          # spread distribution — bottleneck fixed

plt.tight_layout()
plt.show()