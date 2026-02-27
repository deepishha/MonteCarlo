import numpy as np
import matplotlib.pyplot as plt
import math
# Congruential generator (Park–Miller)
def generate_random_numbers_cong(n, seed):
    m = 2**31 - 1
    nums = np.zeros(n)

    for i in range(n):
        seed = (16807 * seed) % m
        nums[i] = seed / m

    return nums


# NumPy random generator
def generate_random_number_python(n, seed):
    np.random.seed(seed)
    nums = np.zeros(n)

    for i in range(n):
        nums[i] = np.random.random()

    return nums


seed = 13245
n = 10000

cong_nums = generate_random_numbers_cong(n, seed)
numpy_nums = generate_random_number_python(n, seed)
#
# # Print side by side
# print(f"{'Index':<5} {'Congruential':<15} {'NumPy':<15}")
# print("-" * 40)
#
#
# for i in range(n):
#     print(f"{i:<5} {cong_nums[i]:<15.10f} {numpy_nums[i]:<15.10f}")
# def test_histogram(random_numbers, bins):
#     plt.hist(random_numbers, bins=bins)
#
# # Create subplots
# plt.figure(figsize=(10, 4))
#
# # Congruential generator histogram
# plt.subplot(1, 2, 1)
# test_histogram(cong_nums, 10)
# plt.title("Congruential RNG")
# plt.xlabel("Value")
# plt.ylabel("Frequency")
#
# # NumPy generator histogram
# plt.subplot(1, 2, 2)
# test_histogram(numpy_nums, 10)
# plt.title("NumPy RNG")
# plt.xlabel("Value")
# plt.ylabel("Frequency")
#
# plt.tight_layout()
# plt.show()


#method 2 : generate 2 numbers at a time and write them as set of x,y in a file
#
# def combine_2_random_numbers_list(cong_nums, numpy_nums):
#     with open("random_numbers.txt", "w") as f:
#         for cong_num in cong_numbers:
#             for numpy_num in numpy_numbers:
#                 f.write(f"{cong_num,numpy_num}\n")
#

cong_numbers = generate_random_numbers_cong(n, 123212)
numpy_numbers = generate_random_numbers_cong(n, 987465)
#
# combine_2_random_numbers_list(cong_nums, numpy_nums)
#
#
# plt.figure(figsize=(10, 4))
# plt.subplot(121)
# plt.scatter(numpy_numbers[:-1], numpy_numbers[1:], alpha=0.6, s=30)
# plt.show()

#generate rn between 0 and 1 by  1. congruential method and by 2. built in function in python 3. calculate mean and variance

print(np.mean(numpy_numbers[:-1]))

print(np.mean(cong_numbers[:-1]))


print(math.sqrt(np.var(numpy_numbers[:-1])))

print(math.sqrt(np.var(cong_numbers[:-1])))

# HW generate 2 different sets of random numbers say {x1} and {x2}