import numpy as np
import matplotlib.pyplot as plt

# x range
x = np.linspace(0, 10, 1000)

# function
f = np.exp(-2 * np.abs(x - 5))

# plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 5))

# Plot 1
ax1.plot(x, f, linewidth=2, label=r'$e^{-2|x-5|}$')
ax1.set_xlabel('x', fontsize=12)
ax1.set_ylabel('f(x)', fontsize=12)
ax1.set_title(r'Plot of $f(x)=e^{-2|x-5|}$ on $[0,10]$', fontsize=14)
ax1.axvline(5, color='red', linestyle='--', label='Peak at x=5')
ax1.grid(True, alpha=0.3)
ax1.legend()

# Plot 2 (add something here or remove it)
ax2.plot(x, f, linewidth=2, color='orange')
ax2.set_xlabel('x', fontsize=12)
ax2.set_ylabel('f(x)', fontsize=12)
ax2.set_title('Same function (different view)', fontsize=14)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()