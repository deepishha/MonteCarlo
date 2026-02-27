import matplotlib.pyplot as plt
import numpy as np
#
# Generate 100 random numbers for x and y coordinates
np.random.seed(42)  # For reproducibility
x = np.random.rand(10000)
y = np.random.rand(10000)
#
# plt.scatter(x, y, alpha=0.6, c='blue', edgecolors='black', s=50)
# plt.xlabel('X values')
# plt.ylabel('Y values')
# plt.title('Scatter Plot of 100 Random Numbers')
# plt.grid(True, alpha=0.3)
#
# plt.show()


# Create figure with subplots
fig = plt.figure(figsize=(14, 10))

# Create a grid layout
gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

# Histogram for x values
ax_hist_x = fig.add_subplot(gs[1, 0])
ax_hist_x.hist(x, bins=20, alpha=0.7, color='blue', edgecolor='black')
ax_hist_x.set_xlabel('X values')
ax_hist_x.set_ylabel('Frequency')
ax_hist_x.set_title('Distribution of X values')
ax_hist_x.grid(True, alpha=0.3)

plt.show()