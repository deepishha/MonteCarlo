import numpy as np
import matplotlib.pyplot as plt

# Generate x values
x = np.linspace(0, 5, 1000)
e = np.e

# Define the function
def y(x):
    return (e / (e - 1)) * (1 - np.exp(-x))

# Calculate y values
y_values = y(x)

# Calculate p(y) = (e/(e-1)) * e^(-y)
p_values = (e / (e - 1)) * np.exp(-y_values)

# Calculate f(y) = e^(-y²)
f_values = np.exp(-y_values**2)
rat_values = []
for y in y_values:
    f = (e**-y**2/e**-y) * (e/(e-1))
    rat_values.append(f)

# Alternative calculation (same result):
# ratio_values = (np.exp(-y_values**2) / np.exp(-y_values)) * ((e - 1) / e)

# Plot
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: y(x) function
ax1.plot(x, y_values, linewidth=2, color='blue')
ax1.set_xlabel('x', fontsize=12)
ax1.set_ylabel('y(x)', fontsize=12)
ax1.set_title(r'$y(x) = \frac{e}{e-1} \cdot (1 - e^{-x})$', fontsize=14)
ax1.grid(True, alpha=0.3)

# Plot 2: p(y) function
ax2.plot(x, rat_values, linewidth=2, color='orange')
ax2.set_xlabel('y', fontsize=12)
ax2.set_ylabel('p(y)', fontsize=12)
ax2.set_title(r'$p(y) = \frac{e}{e-1} \cdot e^{-y}$', fontsize=14)
ax2.grid(True, alpha=0.3)


plt.tight_layout()
plt.show()
