import numpy as np
import matplotlib.pyplot as plt

def f(x):
    return 1.2 - x**4

# Curve
xs = np.linspace(0, 1, 1000)
ys = f(xs)

# Random points
N = 5000
x_rand = np.random.uniform(0, 1, N)
y_rand = np.random.uniform(0, 1.25, N)

# Acceptance condition
accepted = y_rand <= f(x_rand)
rejected = y_rand > f(x_rand)

area = (np.sum(accepted) / N )* 1.2
print(area)
# Plot function
plt.plot(xs, ys, label="f(x)")

# Plot accepted and rejected points
plt.scatter(x_rand[accepted], y_rand[accepted], s=10, label="Accepted")
plt.scatter(x_rand[rejected], y_rand[rejected], s=10, label="Rejected")

plt.ylim(0, 1.25)
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()