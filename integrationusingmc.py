import numpy as np

np.random.seed(1232456)

analytical = np.exp(1) - np.exp(0)

n = 100000
x = np.random.uniform(0, 1, n)
fx = np.exp(x)

monte_carlo = 1.0 * np.mean(fx)
error1 = abs(analytical - monte_carlo)

std_dev = np.std(fx, ddof=0) # the value of error2 goes on increasing by a bit as we increase the ddof. the default value of it in numpy is 0. numpy Assumes you're often working with the complete population or theoretical distributions
# in pandas, it is 1. pandas Assumes you're usually working with samples from a larger dataset
error2 = std_dev / np.sqrt(n)

print(f"error1: {error1}") # actual mistake
print(f"error2: {error2}") # expected mistake
print(f"Monte Carlo and actual difference: {abs(error1 - error2)}")

# plot error vs N (MC steps)

