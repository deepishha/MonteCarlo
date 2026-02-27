
import numpy as np

# Generate two sets of random numbers
x1 = np.random.uniform(0, 1, size=10)  # 10 random numbers between 0 and 1
x2 = np.random.uniform(0, 1, size=10)

print("x1:", x1)
print("x2:", x2)
print()

# Calculate y1 and y2 using the Box-Muller transform
y1 = np.sqrt(-2 * np.log(x1)) * np.cos(2 * np.pi * x2)
y2 = np.sqrt(-2 * np.log(x1)) * np.sin(2 * np.pi * x2)

print("y1:", y1)
print("y2:", y2)
print()

# Verify they follow a normal distribution
print("Mean of y1:", np.mean(y1))
print("Std of y1:", np.std(y1))
print("Mean of y2:", np.mean(y2))
print("Std of y2:", np.std(y2))