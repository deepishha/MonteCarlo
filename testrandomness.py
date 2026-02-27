import numpy as np
from scipy import special, stats
import matplotlib.pyplot as plt

# Generate 100 random numbers
np.random.seed(42)
random_numbers = np.random.rand(10000)


# Convert to binary sequence for NIST tests
# We'll use 16-bit representation for each number
def float_to_binary_sequence(numbers):
    """Convert floating point numbers to binary sequence"""
    binary_sequence = []
    for num in numbers:
        # Scale to 16-bit integer
        int_val = int(num * 65535)
        # Convert to 16-bit binary
        binary = format(int_val, '016b')
        binary_sequence.extend([int(b) for b in binary])
    return np.array(binary_sequence)


binary_seq = float_to_binary_sequence(random_numbers)
n = len(binary_seq)

print("=" * 70)
print("NIST STATISTICAL TEST SUITE FOR RANDOMNESS")
print("=" * 70)
print(f"\nTotal numbers tested: {len(random_numbers)}")
print(f"Binary sequence length: {n} bits")
print("\n" + "=" * 70)


# 1. FREQUENCY (MONOBIT) TEST
def frequency_test(bits):
    """Test if the proportion of 0s and 1s is approximately equal"""
    n = len(bits)
    s = np.sum(2 * bits - 1)  # Convert 0,1 to -1,1
    s_obs = abs(s) / np.sqrt(n)
    p_value = special.erfc(s_obs / np.sqrt(2))
    return p_value


print("\n1. FREQUENCY (MONOBIT) TEST")
print("-" * 70)
p_freq = frequency_test(binary_seq)
ones = np.sum(binary_seq)
zeros = n - ones
print(f"   Ones: {ones}, Zeros: {zeros}")
print(f"   Proportion of 1s: {ones / n:.4f}")
print(f"   P-value: {p_freq:.6f}")
print(f"   Result: {'PASS' if p_freq >= 0.01 else 'FAIL'} (threshold: 0.01)")


# 2. FREQUENCY TEST WITHIN A BLOCK
def block_frequency_test(bits, block_size=10):
    """Test for uniformity of 1s within blocks"""
    n = len(bits)
    num_blocks = n // block_size
    if num_blocks == 0:
        return None

    block_bits = bits[:num_blocks * block_size].reshape(num_blocks, block_size)
    proportions = np.sum(block_bits, axis=1) / block_size
    chi_squared = 4 * block_size * np.sum((proportions - 0.5) ** 2)
    p_value = special.gammaincc(num_blocks / 2, chi_squared / 2)
    return p_value, num_blocks


print("\n2. FREQUENCY TEST WITHIN A BLOCK")
print("-" * 70)
result_block = block_frequency_test(binary_seq, block_size=10)
if result_block:
    p_block, num_blocks = result_block
    print(f"   Block size: 10 bits")
    print(f"   Number of blocks: {num_blocks}")
    print(f"   P-value: {p_block:.6f}")
    print(f"   Result: {'PASS' if p_block >= 0.01 else 'FAIL'} (threshold: 0.01)")
else:
    print("   Insufficient data for test")


# 3. RUNS TEST
def runs_test(bits):
    """Test for oscillation between 0s and 1s"""
    n = len(bits)
    ones = np.sum(bits)
    pi = ones / n

    # Pre-test: check if proportion is within acceptable range
    if abs(pi - 0.5) >= 2 / np.sqrt(n):
        return None, "Failed pre-test"

    # Count runs (sequences of identical bits)
    runs = 1
    for i in range(1, n):
        if bits[i] != bits[i - 1]:
            runs += 1

    p_value = special.erfc(abs(runs - 2 * n * pi * (1 - pi)) / (2 * np.sqrt(2 * n) * pi * (1 - pi)))
    return p_value, f"{runs} runs"


print("\n3. RUNS TEST")
print("-" * 70)
p_runs, runs_info = runs_test(binary_seq)
if p_runs is not None:
    print(f"   {runs_info}")
    print(f"   P-value: {p_runs:.6f}")
    print(f"   Result: {'PASS' if p_runs >= 0.01 else 'FAIL'} (threshold: 0.01)")
else:
    print(f"   {runs_info}")


# 4. LONGEST RUN OF ONES TEST
def longest_run_test(bits):
    """Test for longest run of ones"""
    n = len(bits)

    # Count longest run
    max_run = 0
    current_run = 0
    for bit in bits:
        if bit == 1:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 0

    return max_run


print("\n4. LONGEST RUN OF ONES TEST")
print("-" * 70)
longest_run = longest_run_test(binary_seq)
print(f"   Longest run of ones: {longest_run} bits")
expected = np.log2(n)
print(f"   Expected (approximate): {expected:.2f} bits")
print(f"   Result: {'Reasonable' if longest_run < 2 * expected else 'Suspicious'}")


# 5. KOLMOGOROV-SMIRNOV TEST (on original floats)
def ks_test(numbers):
    """Test if numbers follow uniform distribution [0,1]"""
    statistic, p_value = stats.kstest(numbers, 'uniform')
    return statistic, p_value


print("\n5. KOLMOGOROV-SMIRNOV TEST (Uniform Distribution)")
print("-" * 70)
ks_stat, ks_pval = ks_test(random_numbers)
print(f"   KS Statistic: {ks_stat:.6f}")
print(f"   P-value: {ks_pval:.6f}")
print(f"   Result: {'PASS' if ks_pval >= 0.01 else 'FAIL'} (threshold: 0.01)")


# 6. CHI-SQUARE TEST (on original floats)
def chi_square_test(numbers, num_bins=10):
    """Test if distribution matches uniform"""
    observed, _ = np.histogram(numbers, bins=num_bins, range=(0, 1))
    expected = len(numbers) / num_bins
    chi2 = np.sum((observed - expected) ** 2 / expected)
    p_value = 1 - stats.chi2.cdf(chi2, num_bins - 1)
    return chi2, p_value


print("\n6. CHI-SQUARE TEST (Uniform Distribution)")
print("-" * 70)
chi2, chi2_pval = chi_square_test(random_numbers, num_bins=10)
print(f"   Chi-square statistic: {chi2:.6f}")
print(f"   P-value: {chi2_pval:.6f}")
print(f"   Result: {'PASS' if chi2_pval >= 0.01 else 'FAIL'} (threshold: 0.01)")


# 7. SERIAL CORRELATION TEST
def serial_correlation_test(numbers):
    """Test for correlation between successive values"""
    n = len(numbers)
    if n < 2:
        return None
    correlation = np.corrcoef(numbers[:-1], numbers[1:])[0, 1]
    return correlation


print("\n7. SERIAL CORRELATION TEST")
print("-" * 70)
correlation = serial_correlation_test(random_numbers)
print(f"   Correlation coefficient: {correlation:.6f}")
print(f"   Result: {'PASS' if abs(correlation) < 0.3 else 'FAIL'} (|correlation| < 0.3)")

# SUMMARY
print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)

tests_passed = 0
total_tests = 0

if p_freq >= 0.01:
    tests_passed += 1
total_tests += 1

if result_block and p_block >= 0.01:
    tests_passed += 1
total_tests += 1

if p_runs is not None and p_runs >= 0.01:
    tests_passed += 1
total_tests += 1

if ks_pval >= 0.01:
    tests_passed += 1
total_tests += 1

if chi2_pval >= 0.01:
    tests_passed += 1
total_tests += 1

if abs(correlation) < 0.3:
    tests_passed += 1
total_tests += 1

print(f"\nTests passed: {tests_passed}/{total_tests}")
print(f"Pass rate: {tests_passed / total_tests * 100:.1f}%")

if tests_passed == total_tests:
    print("\n✓ The random number generator appears to be working correctly.")
elif tests_passed >= total_tests * 0.8:
    print("\n⚠ The random number generator shows mostly random behavior.")
else:
    print("\n✗ The random number generator shows non-random patterns.")

print("\nNote: These tests are performed on a small sample (100 numbers).")
print("For more reliable results, use larger samples (>1000 numbers).")
print("=" * 70)

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Histogram of original numbers
axes[0, 0].hist(random_numbers, bins=20, alpha=0.7, color='blue', edgecolor='black')
axes[0, 0].axhline(y=len(random_numbers) / 20, color='red', linestyle='--', label='Expected (uniform)')
axes[0, 0].set_xlabel('Value')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Distribution of Random Numbers')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Q-Q plot
stats.probplot(random_numbers, dist="uniform", plot=axes[0, 1])
axes[0, 1].set_title('Q-Q Plot (Uniform Distribution)')
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Serial plot (lag-1)
axes[1, 0].scatter(random_numbers[:-1], random_numbers[1:], alpha=0.6, s=30)
axes[1, 0].set_xlabel('Value at position n')
axes[1, 0].set_ylabel('Value at position n+1')
axes[1, 0].set_title(f'Serial Correlation Plot (r={correlation:.4f})')
axes[1, 0].grid(True, alpha=0.3)

# Plot 4: Test results summary
test_names = ['Frequency\nTest', 'Block\nFrequency', 'Runs\nTest',
              'K-S\nTest', 'Chi-Square\nTest', 'Serial\nCorrelation']
test_results = []

test_results.append(1 if p_freq >= 0.01 else 0)
test_results.append(1 if (result_block and p_block >= 0.01) else 0)
test_results.append(1 if (p_runs is not None and p_runs >= 0.01) else 0)
test_results.append(1 if ks_pval >= 0.01 else 0)
test_results.append(1 if chi2_pval >= 0.01 else 0)
test_results.append(1 if abs(correlation) < 0.3 else 0)

colors = ['green' if r == 1 else 'red' for r in test_results]
axes[1, 1].bar(test_names, test_results, color=colors, alpha=0.7, edgecolor='black')
axes[1, 1].set_ylim([0, 1.2])
axes[1, 1].set_ylabel('Pass (1) / Fail (0)')
axes[1, 1].set_title('NIST Test Results Summary')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()