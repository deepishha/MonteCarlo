import matplotlib.pyplot as plt
import math
import random

# ============================================================
# 1. RANDOM NUMBER GENERATORS
# ============================================================

# Linear Congruential Generator (LCG)
def generate_lcg(n, seed):
    a = 1664525
    c = 1013904223
    m = 2**32

    numbers = []
    x = seed

    for _ in range(n):
        x = (a * x + c) % m
        numbers.append(x / m)   # normalize to (0,1)

    return numbers


# Python built-in random generator
def generate_python_random(n, seed):
    random.seed(seed)
    return [random.random() for _ in range(n)]


# ============================================================
# 2. AUTOCORRELATION FUNCTION
# ============================================================

def autocorrelation_test(sequence, max_lag):
    n = len(sequence)
    autocorr = []

    for lag in range(1, max_lag + 1):
        s = 0.0
        for i in range(n - lag):
            s += sequence[i] * sequence[i + lag]

        autocorr.append(s / (n - lag))

    return autocorr


# ============================================================
# 3. PARAMETERS
# ============================================================

n = 100000       # number of random values
max_lag = 1000   # number of lags
seed = 12345

# ============================================================
# 4. GENERATE RANDOM NUMBERS
# ============================================================

lcg_numbers = generate_lcg(n, seed)
python_numbers = generate_python_random(n, seed)

# ============================================================
# 5. AUTOCORRELATION COMPUTATION
# ============================================================

autocorr_lcg = autocorrelation_test(lcg_numbers, max_lag)
autocorr_python = autocorrelation_test(python_numbers, max_lag)

# ============================================================
# 6. CONFIDENCE LIMIT
# ============================================================

confidence_limit = 1 / math.sqrt(n)

# ============================================================
# 7. PLOTTING
# ============================================================

lags = list(range(1, max_lag + 1))

plt.figure(figsize=(12, 6))

plt.plot(lags, autocorr_lcg, label="Linear Congruential Generator")
plt.plot(lags, autocorr_python, label="Python Random Generator")

plt.axhline(confidence_limit, linestyle="--", linewidth=1, label="±1/√n")
plt.axhline(-confidence_limit, linestyle="--", linewidth=1)

plt.xlabel("Lag")
plt.ylabel("Autocorrelation")
plt.title("Autocorrelation Test for Random Number Generators")
plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# 8. DECISION
# ============================================================

print("Confidence limit ±1/sqrt(n):", confidence_limit)

print("\nLCG autocorrelated?",
      any(abs(x) > confidence_limit for x in autocorr_lcg))

print("Python RNG autocorrelated?",
      any(abs(x) > confidence_limit for x in autocorr_python))
